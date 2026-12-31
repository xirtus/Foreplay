// SPDX-License-Identifier: MPL-2.0
//! Dry sand under the wind, from drifts against a tent to a sea of dunes.
//!
//! The wind presses harder on the windward flank of a hill and hardest just before its crest, which
//! is why a dune grows at all; behind a steep crest the flow lets go of the ground and leaves a
//! pocket of still air, where the sand it carried falls and slides down the slip face. [`Dunes`]
//! solves exactly that on a grid that wraps round, so a square of it repeats without a seam:
//!
//! 1. the pocket of still air behind every crest (a surface falling at 14 degrees);
//! 2. the push of the wind on the ground under hill and pocket together, solved in one go with a
//!    Fourier transform (Jackson and Hunt 1975, in the form of Kroy, Sauermann and Herrmann 2002);
//! 3. the sand in the air, which needs a few metres to fill up and to settle, taken along the
//!    local wind and booked against the ground to the gram;
//! 4. slides wherever the sand stands steeper than it can.
//!
//! Crescents, long ridges, star dunes, bare lanes and tails behind rocks all come out of these four
//! steps; none of them is drawn. Any height you lay under the sand ([`Dunes::rock`]) is an obstacle:
//! a cliff, or the roof of a tent.

mod fft;
#[cfg(feature = "live")]
pub mod live;
#[cfg(feature = "render")]
pub mod render;
pub mod ripples;
mod sea;
mod soft;
mod steps;

use fft::Fft;
pub use sea::Sea;
pub use soft::{Bed, Wader, Went, turn_to};
pub use steps::{Edge, Tread};

/// Tangent of the steepest slope dry sand keeps, 33 degrees.
pub const REPOSE: f32 = 0.649;
/// Fall of the still pocket behind a crest, 14 degrees.
const POCKET: f32 = 0.249;

fn workers() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)
}

/// Runs `f(first row, rows)` on threads, the rows cut into bands of a multiple of `grain`.
fn bands<T: Send>(a: &mut [T], n: usize, grain: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let rows = a.len() / n;
    let each = rows.div_ceil(workers()).next_multiple_of(grain);
    if rows <= each {
        return f(0, a);
    }
    std::thread::scope(|s| {
        for (k, band) in a.chunks_mut(each * n).enumerate() {
            let f = &f;
            s.spawn(move || f(k * each, band));
        }
    });
}

fn rows<T: Send>(a: &mut [T], n: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    bands(a, n, 1, |first, band| band.chunks_exact_mut(n).enumerate().for_each(|(k, row)| f(first + k, row)));
}

/// The wind over the whole field.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Blow {
    /// Where it blows to, radians from +X towards +Z.
    pub toward: f32,
    /// Friction velocity over flat ground, m/s. Sand starts to move at about 0.22; 0.4 is a windy
    /// day, 0.8 a storm.
    pub speed: f32,
}

impl Default for Blow {
    fn default() -> Self {
        Self { toward: 0.0, speed: 0.45 }
    }
}

/// Friction velocity at which dry dune sand starts to move, m/s.
pub const START: f32 = 0.22;

/// Sand carried by a wind of friction velocity `u` over flat ground once the air is full, as bulk
/// sand in m2/s (Bagnold's law with a threshold).
pub fn full_flux(u: f32) -> f32 {
    let over = (1.0 - (START / u.max(1e-3)).powi(2)).max(0.0);
    // 1.8 * air density / (gravity * bulk density) * u^3
    1.8 * 1.2 / (9.81 * 1600.0) * u * u * u * over
}

/// Cache-line friendly tile side for `f32` (32 * 4 B = 128 B).
const TILE_F32: usize = 32;
/// Cache-line friendly tile side for `[f32; 2]` (16 * 8 B = 128 B).
const TILE_C64: usize = 16;

/// Reusable working buffers cleared lazily and kept empty across `Clone`.
#[derive(Default, Debug)]
struct Scratch {
    ground: Vec<f32>,
    change: Vec<f32>,
    fft_a: Vec<[f32; 2]>,
    fft_spare: Vec<[f32; 2]>,
    t_ground: Vec<f32>,
    t_pocket: Vec<f32>,
    t_sand: Vec<f32>,
    t_push: Vec<[f32; 2]>,
    t_air: Vec<f32>,
    t_slid: Vec<f32>,
    t_pace: Vec<f32>,
    line_last: Vec<f32>,
    line_now: Vec<f32>,
    carry_next: Vec<f32>,
    carry_have: Vec<f32>,
    carry_lo: Vec<u32>,
    carry_f: Vec<f32>,
    k_axis: Vec<f32>,
    exp_axis: Vec<f32>,
}

impl Clone for Scratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Cache-blocked parallel transpose of a square `n x n` `f32` grid.
fn transpose_f32(n: usize, src: &[f32], dst: &mut Vec<f32>) {
    dst.resize(n * n, 0.0);
    if n >= TILE_F32 && n.is_multiple_of(TILE_F32) {
        bands(dst, n, TILE_F32, |first, band| {
            let rows = band.len() / n;
            let mut tile = [[0.0f32; TILE_F32]; TILE_F32];
            for r0 in (0..rows).step_by(TILE_F32) {
                let z0 = first + r0;
                for x0 in (0..n).step_by(TILE_F32) {
                    for (dx, trow) in tile.iter_mut().enumerate() {
                        trow.copy_from_slice(&src[(x0 + dx) * n + z0..(x0 + dx) * n + z0 + TILE_F32]);
                    }
                    for dr in 0..TILE_F32 {
                        let dst_row = &mut band[(r0 + dr) * n + x0..(r0 + dr) * n + x0 + TILE_F32];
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
                dst[r * n + x] = src[x * n + r];
            }
        }
    }
}

/// Cache-blocked parallel transpose of a square `n x n` `[f32; 2]` grid.
fn transpose_c64(n: usize, src: &[[f32; 2]], dst: &mut Vec<[f32; 2]>) {
    dst.resize(n * n, [0.0; 2]);
    if n >= TILE_C64 && n.is_multiple_of(TILE_C64) {
        bands(dst, n, TILE_C64, |first, band| {
            let rows = band.len() / n;
            let mut tile = [[[0.0f32; 2]; TILE_C64]; TILE_C64];
            for r0 in (0..rows).step_by(TILE_C64) {
                let z0 = first + r0;
                for x0 in (0..n).step_by(TILE_C64) {
                    for (dx, trow) in tile.iter_mut().enumerate() {
                        trow.copy_from_slice(&src[(x0 + dx) * n + z0..(x0 + dx) * n + z0 + TILE_C64]);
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
                dst[r * n + x] = src[x * n + r];
            }
        }
    }
}

fn fill_ground(ground: &mut Vec<f32>, rock: &[f32], sand: &[f32]) {
    ground.resize(rock.len(), 0.0);
    for ((g, r), s) in ground.iter_mut().zip(rock).zip(sand) {
        *g = r + s;
    }
}

/// Evaluates `find_pockets` over row-major `ground` (rows along `line`, columns `across`).
fn sweep_pockets_row_major(
    n: usize,
    up: bool,
    side: f32,
    fall: f32,
    ground: &[f32],
    pocket: &mut [f32],
    last: &mut Vec<f32>,
    now: &mut Vec<f32>,
) {
    if side == 0.0 {
        rows(pocket, n, |j, dst_row| {
            let src_row = &ground[j * n..(j + 1) * n];
            let mut prev = f32::MIN;
            if up {
                for &g in &src_row[n * 2 / 3..n] {
                    prev = g.max(prev - fall);
                }
                for (d, &g) in dst_row.iter_mut().zip(src_row) {
                    prev = g.max(prev - fall);
                    *d = prev;
                }
            } else {
                let end = n - n * 2 / 3;
                for &g in src_row[..end].iter().rev() {
                    prev = g.max(prev - fall);
                }
                for (d, &g) in dst_row.iter_mut().zip(src_row).rev() {
                    prev = g.max(prev - fall);
                    *d = prev;
                }
            }
        });
        return;
    }
    last.resize(n, f32::MIN);
    last.fill(f32::MIN);
    now.resize(n, 0.0);
    let n_i32 = n as i32;
    let shift = -side;
    // Pass 1 seeds `last` at the periodic seam without redundant writes; Pass 2 writes 0..n.
    for pass in 0..2 {
        let start_line = if pass == 0 { n * 2 / 3 } else { 0 };
        for line in start_line..n {
            let l = if up { line } else { n - 1 - line };
            let src_row = &ground[l * n..(l + 1) * n];
            for (j, (dst, &g)) in now.iter_mut().zip(src_row).enumerate() {
                let at = j as f32 + shift;
                let lo_f = at.floor();
                let f = at - lo_f;
                let mut i = lo_f as i32;
                if i < 0 {
                    i += n_i32;
                } else if i >= n_i32 {
                    i -= n_i32;
                }
                let iu = i as usize;
                let ju = if iu + 1 == n { 0 } else { iu + 1 };
                let over = last[iu] * (1.0 - f) + last[ju] * f - fall;
                *dst = g.max(over);
            }
            if pass == 1 {
                pocket[l * n..(l + 1) * n].copy_from_slice(now);
            }
            std::mem::swap(last, now);
        }
    }
}

/// Evaluates `carry` over row-major line buffers (rows along `line`, columns `across`).
/// Decouples cell updates (auto-vectorizable, zero store-forwarding hazard) from the L1 scatter.
#[allow(clippy::too_many_arguments)]
fn sweep_carry_row_major(
    n: usize,
    up: bool,
    cell: f32,
    side: f32,
    sign: f32,
    start: f32,
    norm: f32,
    unit: f32,
    part: f32,
    drop: f32,
    ground: &[f32],
    sand: &mut [f32],
    pocket: &[f32],
    push: &[[f32; 2]],
    air: &mut [f32],
    slid: &mut [f32],
    pace: &[f32],
    now: &mut Vec<f32>,
    next: &mut Vec<f32>,
    carry_have: &mut Vec<f32>,
    carry_lo: &mut Vec<u32>,
    carry_f: &mut Vec<f32>,
) {
    next.resize(n, 0.0);
    carry_have.resize(n, 0.0);
    carry_lo.resize(n, 0);
    carry_f.resize(n, 0.0);
    if pace.is_empty() {
        sweep_carry_impl::<false>(
            n, up, cell, side, sign, start, norm, unit, part, drop,
            ground, sand, pocket, push, air, slid, pace, now, next, carry_have, carry_lo, carry_f,
        );
    } else {
        sweep_carry_impl::<true>(
            n, up, cell, side, sign, start, norm, unit, part, drop,
            ground, sand, pocket, push, air, slid, pace, now, next, carry_have, carry_lo, carry_f,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn sweep_carry_impl<const HAS_PACE: bool>(
    n: usize,
    up: bool,
    cell: f32,
    side: f32,
    sign: f32,
    start: f32,
    norm: f32,
    unit: f32,
    part: f32,
    drop: f32,
    ground: &[f32],
    sand: &mut [f32],
    pocket: &[f32],
    push: &[[f32; 2]],
    air: &mut [f32],
    slid: &mut [f32],
    pace: &[f32],
    now: &mut Vec<f32>,
    next: &mut Vec<f32>,
    carry_have: &mut [f32],
    carry_lo: &mut [u32],
    carry_f: &mut [f32],
) {
    let inv_cell = 1.0 / cell;
    let inv_unit = 1.0 / unit;
    let inv_still = 1.0 / (0.06 * cell);
    let lean_scale = 0.5 * inv_cell;
    let n_i32 = n as i32;
    for line in 0..n {
        let l = if up { line } else { n - 1 - line };
        let off = l * n;
        let g_row = &ground[off..off + n];
        let s_row = &mut sand[off..off + n];
        let p_row = &pocket[off..off + n];
        let push_row = &push[off..off + n];
        let a_row = &mut air[off..off + n];
        let slid_row = &mut slid[off..off + n];
        let pace_row = if HAS_PACE { &pace[off..off + n] } else { &[] };

        // Pass 1: independent per-cell physics + advection target (stays in L1).
        for j in 0..n {
            let [along, across] = push_row[j];
            let g = g_row[j];
            let still = ((p_row[j] - g) * inv_still - 0.3).clamp(0.0, 1.0);
            let one_minus_still = 1.0 - still;
            let press = if one_minus_still > 0.0 {
                (along * along + across * across).sqrt() * one_minus_still
            } else {
                0.0
            };
            let hold = if press > start {
                (press - start) * norm * press.sqrt() * unit
            } else {
                0.0
            };
            let have = now[j];
            let mut change = if hold < have {
                (hold - have) * (part + (drop - part) * still)
            } else {
                // no more than lies there
                ((hold - have) * part).min(s_row[j] * cell)
            };
            if HAS_PACE {
                change *= pace_row[j];
            }
            if slid_row[j] < 0.0 {
                // moving sand wipes out a path
                slid_row[j] = (slid_row[j] + 4.0 * change.abs() * inv_cell).min(0.0);
            }
            s_row[j] = (s_row[j] - change * inv_cell).max(0.0);
            let have = have + change;
            a_row[j] = have * inv_unit;
            let prev_j = if j == 0 { n - 1 } else { j - 1 };
            let next_j = if j + 1 == n { 0 } else { j + 1 };
            let lean = (g_row[prev_j] - g_row[next_j]) * lean_scale;
            let wind_turn = if one_minus_still > 0.0 {
                (across / along.max(0.35)).clamp(-0.7, 0.7) * one_minus_still * sign
            } else {
                0.0
            };
            let to = j as f32 + (side + wind_turn + 0.12 * lean.clamp(-0.7, 0.7)).clamp(-1.6, 1.6);
            let lo_f = to.floor();
            let mut lo = lo_f as i32;
            if lo < 0 {
                lo += n_i32;
            } else if lo >= n_i32 {
                lo -= n_i32;
            }
            carry_have[j] = have;
            carry_lo[j] = lo as u32;
            carry_f[j] = to - lo_f;
        }

        // Pass 2: scatter L1-buffered flux into `next`.
        next.fill(0.0);
        for j in 0..n {
            let lo = carry_lo[j] as usize;
            let hi = if lo + 1 == n { 0 } else { lo + 1 };
            let h = carry_have[j];
            let f = carry_f[j];
            next[lo] += h * (1.0 - f);
            next[hi] += h * f;
        }
        std::mem::swap(now, next);
    }
}

/// Computes one row of `creep` change, splitting interior from the 1-cell wrap border.
#[inline(always)]
fn creep_cell(
    i: usize,
    l: usize,
    r: usize,
    u: usize,
    d_idx: usize,
    ul: usize,
    ur: usize,
    dl: usize,
    dr: usize,
    ground: &[f32],
    sand: &[f32],
    air: &[f32],
    pace: &[f32],
    has_pace: bool,
) -> f32 {
    let hi = ground[i];
    let si = sand[i];
    let ai = air[i];
    let pi = if has_pace { pace[i] } else { 1.0 };
    let mut sum = 0.0f32;
    let mut acc = |k: usize, share: f32| {
        let d = ground[k] - hi;
        let most = if d > 0.0 { sand[k] } else { si };
        let base = (d.abs() * share * (ai + air[k]).min(2.0)).min(most * 0.1).copysign(d);
        sum += if has_pace { base * pi.min(pace[k]) } else { base };
    };
    acc(l, 0.045);
    acc(r, 0.045);
    acc(u, 0.045);
    acc(d_idx, 0.045);
    acc(ul, 0.022);
    acc(ur, 0.022);
    acc(dl, 0.022);
    acc(dr, 0.022);
    sum
}

/// Computes one row of `slide` flux into `row`, given top/here/bottom rows of `ground` and `sand`.
#[inline(always)]
fn slide_row_no_pace(
    n: usize,
    near: f32,
    far: f32,
    g_up: &[f32],
    g_here: &[f32],
    g_dn: &[f32],
    s_up: &[f32],
    s_here: &[f32],
    s_dn: &[f32],
    out: &mut [f32],
) {
    let pair = |g_k: f32, s_k: f32, h: f32, s: f32, lim: f32, share: f32| -> f32 {
        let d = g_k - h;
        let over = d.abs() - lim;
        if over > 0.0 {
            let most = if d > 0.0 { s_k } else { s };
            (over * share).min(most * 0.12).copysign(d)
        } else {
            0.0
        }
    };
    // Left border (x = 0)
    {
        let (h, s) = (g_here[0], s_here[0]);
        let (l, r) = (n - 1, 1);
        out[0] = pair(g_here[l], s_here[l], h, s, near, 0.16)
            + pair(g_here[r], s_here[r], h, s, near, 0.16)
            + pair(g_up[0], s_up[0], h, s, near, 0.16)
            + pair(g_dn[0], s_dn[0], h, s, near, 0.16)
            + pair(g_up[l], s_up[l], h, s, far, 0.08)
            + pair(g_up[r], s_up[r], h, s, far, 0.08)
            + pair(g_dn[l], s_dn[l], h, s, far, 0.08)
            + pair(g_dn[r], s_dn[r], h, s, far, 0.08);
    }
    // Branchless interior (1..n-1)
    for x in 1..n - 1 {
        let (h, s) = (g_here[x], s_here[x]);
        out[x] = pair(g_here[x - 1], s_here[x - 1], h, s, near, 0.16)
            + pair(g_here[x + 1], s_here[x + 1], h, s, near, 0.16)
            + pair(g_up[x], s_up[x], h, s, near, 0.16)
            + pair(g_dn[x], s_dn[x], h, s, near, 0.16)
            + pair(g_up[x - 1], s_up[x - 1], h, s, far, 0.08)
            + pair(g_up[x + 1], s_up[x + 1], h, s, far, 0.08)
            + pair(g_dn[x - 1], s_dn[x - 1], h, s, far, 0.08)
            + pair(g_dn[x + 1], s_dn[x + 1], h, s, far, 0.08);
    }
    // Right border (x = n - 1)
    if n > 1 {
        let x = n - 1;
        let (h, s) = (g_here[x], s_here[x]);
        let (l, r) = (x - 1, 0);
        out[x] = pair(g_here[l], s_here[l], h, s, near, 0.16)
            + pair(g_here[r], s_here[r], h, s, near, 0.16)
            + pair(g_up[x], s_up[x], h, s, near, 0.16)
            + pair(g_dn[x], s_dn[x], h, s, near, 0.16)
            + pair(g_up[l], s_up[l], h, s, far, 0.08)
            + pair(g_up[r], s_up[r], h, s, far, 0.08)
            + pair(g_dn[l], s_dn[l], h, s, far, 0.08)
            + pair(g_dn[r], s_dn[r], h, s, far, 0.08);
    }
}

#[inline(always)]
fn slide_row_with_pace(
    n: usize,
    near: f32,
    far: f32,
    g_up: &[f32],
    g_here: &[f32],
    g_dn: &[f32],
    s_up: &[f32],
    s_here: &[f32],
    s_dn: &[f32],
    p_up: &[f32],
    p_here: &[f32],
    p_dn: &[f32],
    out: &mut [f32],
) {
    let pair = |g_k: f32, s_k: f32, p_k: f32, h: f32, s: f32, p: f32, lim: f32, share: f32| -> f32 {
        let d = g_k - h;
        let over = d.abs() - lim;
        if over > 0.0 {
            let most = if d > 0.0 { s_k } else { s };
            let slower = (p.min(p_k) * 50.0).min(1.0);
            (over * share).min(most * 0.12).copysign(d) * slower
        } else {
            0.0
        }
    };
    for x in 0..n {
        let (l, r) = (if x == 0 { n - 1 } else { x - 1 }, if x + 1 == n { 0 } else { x + 1 });
        let (h, s, p) = (g_here[x], s_here[x], p_here[x]);
        out[x] = pair(g_here[l], s_here[l], p_here[l], h, s, p, near, 0.16)
            + pair(g_here[r], s_here[r], p_here[r], h, s, p, near, 0.16)
            + pair(g_up[x], s_up[x], p_up[x], h, s, p, near, 0.16)
            + pair(g_dn[x], s_dn[x], p_dn[x], h, s, p, near, 0.16)
            + pair(g_up[l], s_up[l], p_up[l], h, s, p, far, 0.08)
            + pair(g_up[r], s_up[r], p_up[r], h, s, p, far, 0.08)
            + pair(g_dn[l], s_dn[l], p_dn[l], h, s, p, far, 0.08)
            + pair(g_dn[r], s_dn[r], p_dn[r], h, s, p, far, 0.08);
    }
}

#[inline(always)]
fn steepest_row(
    n: usize,
    inv_cell: f32,
    g_here: &[f32],
    g_dn: &[f32],
    s_here: &[f32],
    s_dn: &[f32],
    p_here: &[f32],
) -> f32 {
    let mut worst = 0.0f32;
    let has_pace = !p_here.is_empty();
    for x in 0..n {
        if has_pace && p_here[x] < 0.5 {
            continue;
        }
        let gi = g_here[x];
        let si = s_here[x];
        let rx = if x + 1 == n { 0 } else { x + 1 };
        let dx = gi - g_here[rx];
        if (if dx > 0.0 { si } else { s_here[rx] }) > 0.05 {
            worst = worst.max(dx.abs() * inv_cell);
        }
        let dz = gi - g_dn[x];
        if (if dz > 0.0 { si } else { s_dn[x] }) > 0.05 {
            worst = worst.max(dz.abs() * inv_cell);
        }
    }
    worst
}

/// Runs `rounds` calls of `slide(per_round)` stopping early when `steepest < stop_slope`,
/// keeping one thread team alive across every iteration with 1-row halo exchanges.
#[allow(clippy::too_many_arguments)]
fn slide_team(
    n: usize,
    cell: f32,
    rock: &[f32],
    sand: &mut [f32],
    ground: &mut [f32],
    slid: &mut [f32],
    pace: &[f32],
    change: &mut Vec<f32>,
    rounds: usize,
    per_round: usize,
    stop_slope: Option<f32>,
) {
    let (near, far) = (REPOSE * cell, REPOSE * cell * std::f32::consts::SQRT_2);
    let inv_cell = 1.0 / cell;
    let total_iters = rounds * per_round;
    let each = n.div_ceil(workers());
    let num_bands = n.div_ceil(each);
    if num_bands <= 1 || total_iters == 0 {
        change.resize(n * n, 0.0);
        let has_pace = !pace.is_empty();
        for iter in 0..total_iters {
            if iter % per_round == 0 {
                slid.iter_mut().filter(|s| **s > 0.0).for_each(|s| *s *= 0.97);
            }
            for z in 0..n {
                let up = if z == 0 { n - 1 } else { z - 1 } * n;
                let here = z * n;
                let dn = if z + 1 == n { 0 } else { z + 1 } * n;
                if has_pace {
                    slide_row_with_pace(
                        n, near, far,
                        &ground[up..up + n], &ground[here..here + n], &ground[dn..dn + n],
                        &sand[up..up + n], &sand[here..here + n], &sand[dn..dn + n],
                        &pace[up..up + n], &pace[here..here + n], &pace[dn..dn + n],
                        &mut change[here..here + n],
                    );
                } else {
                    slide_row_no_pace(
                        n, near, far,
                        &ground[up..up + n], &ground[here..here + n], &ground[dn..dn + n],
                        &sand[up..up + n], &sand[here..here + n], &sand[dn..dn + n],
                        &mut change[here..here + n],
                    );
                }
            }
            for (((s, g), r), (c, sl)) in sand.iter_mut().zip(ground.iter_mut()).zip(rock).zip(change.iter().zip(slid.iter_mut())) {
                let ns = (*s + c).max(0.0);
                *s = ns;
                *g = r + ns;
                *sl = if *sl < 0.0 { (*sl + 4.0 * c.abs()).min(0.0) } else { *sl + c.abs() };
            }
            if let Some(lim) = stop_slope
                && iter % per_round == per_round - 1
            {
                let mut worst = 0.0f32;
                for z in 0..n {
                    let here = z * n;
                    let dn = if z + 1 == n { 0 } else { z + 1 } * n;
                    let p_here = if has_pace { &pace[here..here + n] } else { &[] };
                    worst = worst.max(steepest_row(
                        n, inv_cell,
                        &ground[here..here + n], &ground[dn..dn + n],
                        &sand[here..here + n], &sand[dn..dn + n],
                        p_here,
                    ));
                }
                if worst < lim {
                    break;
                }
            }
        }
        return;
    }

    use std::sync::{
        Barrier, Mutex,
        atomic::{AtomicU32, Ordering},
    };
    struct HaloSlot {
        top_g: Vec<f32>,
        top_s: Vec<f32>,
        bot_g: Vec<f32>,
        bot_s: Vec<f32>,
    }
    impl HaloSlot {
        fn new(n: usize) -> Self {
            Self {
                top_g: vec![0.0; n],
                top_s: vec![0.0; n],
                bot_g: vec![0.0; n],
                bot_s: vec![0.0; n],
            }
        }
        fn fill_from(&mut self, band_g: &[f32], band_s: &[f32], n: usize) {
            let last = band_g.len() - n;
            self.top_g.copy_from_slice(&band_g[..n]);
            self.top_s.copy_from_slice(&band_s[..n]);
            self.bot_g.copy_from_slice(&band_g[last..]);
            self.bot_s.copy_from_slice(&band_s[last..]);
        }
    }

    let has_pace = !pace.is_empty();
    let halos: Vec<[Mutex<HaloSlot>; 2]> = (0..num_bands)
        .map(|_| [Mutex::new(HaloSlot::new(n)), Mutex::new(HaloSlot::new(n))])
        .collect();
    let barrier = Barrier::new(num_bands);
    let round_max: Vec<AtomicU32> = (0..rounds).map(|_| AtomicU32::new(0)).collect();
    let stride = each * n;

    std::thread::scope(|scope| {
        for (k, (((s_band, g_band), r_band), sl_band)) in sand
            .chunks_mut(stride)
            .zip(ground.chunks_mut(stride))
            .zip(rock.chunks(stride))
            .zip(slid.chunks_mut(stride))
            .enumerate()
        {
            let halos = &halos;
            let barrier = &barrier;
            let round_max = &round_max;
            let z0 = k * each;
            let h = s_band.len() / n;
            let prev_k = if k == 0 { num_bands - 1 } else { k - 1 };
            let next_k = if k + 1 == num_bands { 0 } else { k + 1 };
            let prev_z = if z0 == 0 { n - 1 } else { z0 - 1 } * n;
            let next_z = if z0 + h == n { 0 } else { z0 + h } * n;
            let p_up_edge = if has_pace { &pace[prev_z..prev_z + n] } else { &[] };
            let p_dn_edge = if has_pace { &pace[next_z..next_z + n] } else { &[] };
            let p_band = if has_pace { &pace[z0 * n..z0 * n + h * n] } else { &[] };

            scope.spawn(move || {
                // Keep band-local flux scratch inside L2 cache.
                let mut local_change = vec![0.0f32; h * n];
                let mut top_g = vec![0.0f32; n];
                let mut top_s = vec![0.0f32; n];
                let mut bot_g = vec![0.0f32; n];
                let mut bot_s = vec![0.0f32; n];
                halos[k][0].lock().unwrap().fill_from(g_band, s_band, n);
                barrier.wait();

                for iter in 0..total_iters {
                    let cur = iter & 1;
                    let nxt = cur ^ 1;
                    if iter % per_round == 0 {
                        for sl in sl_band.iter_mut() {
                            if *sl > 0.0 {
                                *sl *= 0.97;
                            }
                        }
                    }
                    {
                        let pg = halos[prev_k][cur].lock().unwrap();
                        top_g.copy_from_slice(&pg.bot_g);
                        top_s.copy_from_slice(&pg.bot_s);
                    }
                    {
                        let ng = halos[next_k][cur].lock().unwrap();
                        bot_g.copy_from_slice(&ng.top_g);
                        bot_s.copy_from_slice(&ng.top_s);
                    }
                    for r in 0..h {
                        let off = r * n;
                        let (g_up, s_up) = if r == 0 {
                            (&top_g[..], &top_s[..])
                        } else {
                            (&g_band[off - n..off], &s_band[off - n..off])
                        };
                        let (g_dn, s_dn) = if r + 1 == h {
                            (&bot_g[..], &bot_s[..])
                        } else {
                            (&g_band[off + n..off + 2 * n], &s_band[off + n..off + 2 * n])
                        };
                        if has_pace {
                            let p_up = if r == 0 { p_up_edge } else { &p_band[off - n..off] };
                            let p_dn = if r + 1 == h { p_dn_edge } else { &p_band[off + n..off + 2 * n] };
                            slide_row_with_pace(
                                n, near, far, g_up, &g_band[off..off + n], g_dn,
                                s_up, &s_band[off..off + n], s_dn,
                                p_up, &p_band[off..off + n], p_dn,
                                &mut local_change[off..off + n],
                            );
                        } else {
                            slide_row_no_pace(
                                n, near, far, g_up, &g_band[off..off + n], g_dn,
                                s_up, &s_band[off..off + n], s_dn,
                                &mut local_change[off..off + n],
                            );
                        }
                    }
                    for (((s, g), r), (c, sl)) in s_band
                        .iter_mut()
                        .zip(g_band.iter_mut())
                        .zip(r_band)
                        .zip(local_change.iter().zip(sl_band.iter_mut()))
                    {
                        let ns = (*s + c).max(0.0);
                        *s = ns;
                        *g = r + ns;
                        *sl = if *sl < 0.0 { (*sl + 4.0 * c.abs()).min(0.0) } else { *sl + c.abs() };
                    }
                    halos[k][nxt].lock().unwrap().fill_from(g_band, s_band, n);
                    barrier.wait();

                    if let Some(lim) = stop_slope
                        && iter % per_round == per_round - 1
                    {
                        let round = iter / per_round;
                        {
                            let ng = halos[next_k][nxt].lock().unwrap();
                            bot_g.copy_from_slice(&ng.top_g);
                            bot_s.copy_from_slice(&ng.top_s);
                        }
                        let mut worst = 0.0f32;
                        for r in 0..h {
                            let off = r * n;
                            let (g_dn, s_dn) = if r + 1 == h {
                                (&bot_g[..], &bot_s[..])
                            } else {
                                (&g_band[off + n..off + 2 * n], &s_band[off + n..off + 2 * n])
                            };
                            let p_here = if has_pace { &p_band[off..off + n] } else { &[] };
                            worst = worst.max(steepest_row(
                                n, inv_cell, &g_band[off..off + n], g_dn, &s_band[off..off + n], s_dn, p_here,
                            ));
                        }
                        round_max[round].fetch_max(worst.to_bits(), Ordering::Relaxed);
                        barrier.wait();
                        if f32::from_bits(round_max[round].load(Ordering::Acquire)) < lim {
                            break;
                        }
                    }
                }
            });
        }
    });
}

#[derive(Clone, Debug)]
pub struct Dunes {
    n: usize,
    cell: f32,
    /// How far the wind carries sand before the air is full, metres.
    pub fill: f32,
    /// Ground that never moves, metres; row by row along X, rows along Z.
    pub rock: Vec<f32>,
    /// Depth of loose sand on it, metres.
    pub sand: Vec<f32>,
    /// Sand in the air over each cell, 1 = what flat ground gives this wind.
    pub air: Vec<f32>,
    /// Top of the still air behind crests, metres (the ground itself where there is none).
    pub pocket: Vec<f32>,
    /// The push of the wind on the ground against that on flat ground, along and across the wind.
    pub push: Vec<[f32; 2]>,
    /// How lately and how much sand slid here, metres, fading. Below 0: ground that feet and hooves
    /// keep trodden, -1 on a busy path. No ripples stand there.
    pub slid: Vec<f32>,
    /// How fast the ground itself changes, cell by cell: 0 never, 1 with the wind. Empty means 1
    /// everywhere. The wind blows on over ground that holds still; see [`Dunes::steady_round`].
    pub pace: Vec<f32>,
    /// Sand crossing the edge of the sweep, m2 for each cell, kept between steps.
    aloft: Vec<f32>,
    aloft_way: (bool, bool),
    fft: Fft,
    seconds: f64,
    scratch: Scratch,
}

/// One cell of the way the wind goes over the grid: rows across it, taken one after another.
struct Way {
    /// The wind runs mostly along X (or Z), and towards the high end.
    along_x: bool,
    up: bool,
    /// Sideways cells for one cell along, and the length of that step in cells.
    side: f32,
    step: f32,
}

impl Way {
    fn new(b: Blow) -> Self {
        let (s, c) = (libm::sinf(b.toward), libm::cosf(b.toward));
        let along_x = c.abs() >= s.abs();
        let (main, other) = if along_x { (c, s) } else { (s, c) };
        let side = other / main.abs();
        Self { along_x, up: main >= 0.0, side, step: (1.0 + side * side).sqrt() }
    }
    fn at(&self, n: usize, line: usize, across: usize) -> usize {
        let l = if self.up { line } else { n - 1 - line };
        if self.along_x { across * n + l } else { l * n + across }
    }
    fn read(&self, n: usize, line: usize, src: &[f32], to: &mut [f32]) {
        for (j, v) in to.iter_mut().enumerate() {
            *v = src[self.at(n, line, j)];
        }
    }
}

impl Dunes {
    /// Bare flat ground of `n` by `n` cells of `cell` metres; `n` is a power of two.
    pub fn new(n: usize, cell: f32) -> Self {
        let z = vec![0.0; n * n];
        Self {
            n,
            cell,
            fill: cell.max(0.9),
            rock: z.clone(),
            sand: z.clone(),
            air: z.clone(),
            pocket: z.clone(),
            push: vec![[1.0, 0.0]; n * n],
            slid: z,
            pace: Vec::new(),
            aloft: vec![0.0; n],
            aloft_way: (true, true),
            fft: Fft::new(n),
            seconds: 0.0,
            scratch: Scratch::default(),
        }
    }

    pub fn side(&self) -> usize {
        self.n
    }
    pub fn cell(&self) -> f32 {
        self.cell
    }
    /// Seconds of wind so far.
    pub fn seconds(&self) -> f64 {
        self.seconds
    }
    pub fn ground(&self, i: usize) -> f32 {
        self.rock[i] + self.sand[i]
    }

    /// All the sand there is, on the ground and in the air, m3.
    pub fn volume(&self) -> f64 {
        let a = f64::from(self.cell);
        (self.sand.iter().map(|&s| f64::from(s)).sum::<f64>()) * a * a + self.aloft.iter().map(|&s| f64::from(s)).sum::<f64>() * a
    }

    /// Height of the surface at a point, metres; the field repeats for ever.
    pub fn height(&self, x: f32, z: f32) -> f32 {
        self.sample(x, z, |i| self.ground(i))
    }

    pub fn sample(&self, x: f32, z: f32, of: impl Fn(usize) -> f32) -> f32 {
        let (u, v) = (x / self.cell - 0.5, z / self.cell - 0.5);
        let (i, j) = (u.floor(), v.floor());
        let (a, b) = (u - i, v - j);
        let m = self.n as i64;
        let at = |i: f32, j: f32| of((j as i64).rem_euclid(m) as usize * self.n + (i as i64).rem_euclid(m) as usize);
        let lo = at(i, j) * (1.0 - a) + at(i + 1.0, j) * a;
        let hi = at(i, j + 1.0) * (1.0 - a) + at(i + 1.0, j + 1.0) * a;
        lo * (1.0 - b) + hi * b
    }

    /// Height of the smooth surface that is drawn (a cubic B-spline through the cells).
    pub fn smooth_height(&self, x: f32, z: f32) -> f32 {
        let (u, v) = (x / self.cell - 0.5, z / self.cell - 0.5);
        let (i, j) = (u.floor(), v.floor());
        let w = |f: f32| {
            let e = 1.0 - f;
            [e * e * e / 6.0, (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0, (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0, f * f * f / 6.0]
        };
        let (a, b, m) = (w(u - i), w(v - j), self.n as i64);
        let mut sum = 0.0;
        for (r, b) in b.iter().enumerate() {
            for (c, a) in a.iter().enumerate() {
                let at = (j as i64 + r as i64 - 1).rem_euclid(m) as usize * self.n + (i as i64 + c as i64 - 1).rem_euclid(m) as usize;
                sum += a * b * self.ground(at);
            }
        }
        sum
    }

    /// The same field on a grid twice as fine, with every sand depth kept.
    pub fn finer(&self) -> Self {
        let mut d = Self::new(self.n * 2, self.cell * 0.5);
        let up = |a: &[f32]| -> Vec<f32> {
            let c = d.cell;
            (0..d.n * d.n).map(|i| self.sample(((i % d.n) as f32 + 0.5) * c, ((i / d.n) as f32 + 0.5) * c, |k| a[k])).collect()
        };
        (d.rock, d.sand) = (up(&self.rock), up(&self.sand));
        d.seconds = self.seconds;
        d
    }

    /// Heaps the sand up in soft lumps about `wide` metres across and up to `tall` higher or lower,
    /// for the wind to start from. Takes no sand from bare ground.
    pub fn lumps(&mut self, tall: f32, wide: f32, seed: u32) {
        let size = self.n as f32 * self.cell;
        let k = (size / wide).round().max(1.0) as usize;
        let dot = |i: usize, j: usize| ripples::noise((j % k * k + i % k) as u32 ^ seed.wrapping_mul(0x9e37_79b9)) * 2.0 - 1.0;
        for i in 0..self.n * self.n {
            let at = |v: usize| (v as f32 + 0.5) / self.n as f32 * k as f32;
            let (x, z) = (at(i % self.n), at(i / self.n));
            let (a, b) = (x.fract(), z.fract());
            let (a, b) = (a * a * (3.0 - 2.0 * a), b * b * (3.0 - 2.0 * b));
            let (x, z) = (x as usize, z as usize);
            let v = (dot(x, z) * (1.0 - a) + dot(x + 1, z) * a) * (1.0 - b) + (dot(x, z + 1) * (1.0 - a) + dot(x + 1, z + 1) * a) * b;
            self.sand[i] = (self.sand[i] + tall * v).max(0.0);
        }
    }

    /// The longest step that moves the ground no more than a third of a cell at a slip face.
    pub fn longest_step(&self, wind: Blow) -> f32 {
        0.35 * self.cell * self.cell / full_flux(wind.speed).max(1e-9)
    }

    /// Lets the wind blow for `dt` seconds, in as many steps as it needs.
    pub fn blow(&mut self, wind: Blow, dt: f32) {
        let parts = (dt / self.longest_step(wind)).ceil().clamp(1.0, 1e6);
        for _ in 0..parts as usize {
            self.step(wind, dt / parts);
        }
    }

    fn step(&mut self, wind: Blow, dt: f32) {
        self.seconds += f64::from(dt);
        let (n, w) = (self.n, Way::new(wind));
        fill_ground(&mut self.scratch.ground, &self.rock, &self.sand);
        if w.along_x && w.side != 0.0 {
            // Keep pockets -> push -> carry in sequential line-major transposed layout.
            transpose_f32(n, &self.scratch.ground, &mut self.scratch.t_ground);
            self.scratch.t_pocket.resize(n * n, 0.0);
            let fall = POCKET * self.cell * w.step;
            sweep_pockets_row_major(
                n, w.up, w.side, fall,
                &self.scratch.t_ground,
                &mut self.scratch.t_pocket,
                &mut self.scratch.line_last,
                &mut self.scratch.line_now,
            );
            transpose_f32(n, &self.scratch.t_pocket, &mut self.pocket);
            self.find_push_from(wind, true);
            transpose_c64(n, &self.scratch.t_push, &mut self.push);
            self.carry_with_ground(wind, dt, true);
        } else {
            self.find_pockets(wind);
            self.find_push_from(wind, false);
            self.carry_with_ground(wind, dt, false);
        }
        fill_ground(&mut self.scratch.ground, &self.rock, &self.sand);
        self.creep_with_ground();
        // the lee side takes as many slides as it needs to stand
        slide_team(
            n,
            self.cell,
            &self.rock,
            &mut self.sand,
            &mut self.scratch.ground,
            &mut self.slid,
            &self.pace,
            &mut self.scratch.change,
            6,
            6,
            Some(REPOSE * 1.12),
        );
    }

    /// Keeps the ground steady round someone while the hills further off go on wandering: `slow` is
    /// the pace within `near` metres, full pace begins at `far`. Call it again as they walk. No sand
    /// is made or lost at the border.
    pub fn steady_round(&mut self, x: f32, z: f32, near: f32, far: f32, slow: f32) {
        let (n, cell) = (self.n, self.cell);
        let size = n as f32 * cell;
        self.pace.resize(n * n, 1.0);
        // the field repeats: the nearest copy counts
        let off = |a: f32, b: f32| ((a - b + size * 0.5).rem_euclid(size) - size * 0.5).abs();
        rows(&mut self.pace, n, |j, row| {
            for (i, p) in row.iter_mut().enumerate() {
                let r = off((i as f32 + 0.5) * cell, x).hypot(off((j as f32 + 0.5) * cell, z));
                let t = ((r - near) / (far - near).max(1e-3)).clamp(0.0, 1.0);
                *p = slow + (1.0 - slow) * t * t * (3.0 - 2.0 * t);
            }
        });
    }

    /// The top of the still air: from every crest a surface that falls no faster than 14 degrees.
    fn find_pockets(&mut self, wind: Blow) {
        let (n, w) = (self.n, Way::new(wind));
        let fall = POCKET * self.cell * w.step;
        fill_ground(&mut self.scratch.ground, &self.rock, &self.sand);
        if w.along_x {
            if w.side == 0.0 {
                // Cardinal +-X rows are independent and contiguous in memory.
                sweep_pockets_row_major(
                    n, w.up, 0.0, fall,
                    &self.scratch.ground,
                    &mut self.pocket,
                    &mut self.scratch.line_last,
                    &mut self.scratch.line_now,
                );
            } else {
                transpose_f32(n, &self.scratch.ground, &mut self.scratch.t_ground);
                self.scratch.t_pocket.resize(n * n, 0.0);
                sweep_pockets_row_major(
                    n, w.up, w.side, fall,
                    &self.scratch.t_ground,
                    &mut self.scratch.t_pocket,
                    &mut self.scratch.line_last,
                    &mut self.scratch.line_now,
                );
                transpose_f32(n, &self.scratch.t_pocket, &mut self.pocket);
            }
        } else {
            sweep_pockets_row_major(
                n, w.up, w.side, fall,
                &self.scratch.ground,
                &mut self.pocket,
                &mut self.scratch.line_last,
                &mut self.scratch.line_now,
            );
        }
    }

    /// For every point the height above it at which the sun comes in, with
    /// the sun `up` (tangent of its height) and its light travelling `toward` (as in [`Blow`]).
    /// Below 0 where it already shines, down to -0.5, so that the edge of a shadow lies between points.
    pub fn shade(&self, toward: f32, up: f32) -> Vec<f32> {
        let (n, w) = (self.n, Way::new(Blow { toward, speed: 0.0 }));
        let fall = up.max(0.01) * self.cell * w.step;
        let ground: Vec<f32> = self.rock.iter().zip(&self.sand).map(|(a, b)| a + b).collect();
        let (mut last, mut now, mut own) = (vec![f32::MIN; n], vec![0.0; n], vec![0.0; n]);
        let mut out = vec![0.0; n * n];
        for line in (0..2 * n).map(|k| k % n) {
            w.read(n, line, &ground, &mut own);
            for j in 0..n {
                let over = between(&last, j as f32 - w.side) - fall;
                out[w.at(n, line, j)] = (over - own[j]).max(-0.5);
                now[j] = own[j].max(over);
            }
            std::mem::swap(&mut last, &mut now);
        }
        // where the sun only just grazes the sand, a centimetre decides: even that out between
        // neighbours, or the grid shows as a honeycomb of light
        let mut even = out.clone();
        for (i, e) in even.iter_mut().enumerate() {
            let own = out[i];
            if own.abs() > 0.4 {
                continue;
            }
            let (x, z) = (i % n, i / n);
            let mut sum = own * 4.0;
            for (dx, dz, k) in [(1, 0, 2.0), (n - 1, 0, 2.0), (0, 1, 2.0), (0, n - 1, 2.0), (1, 1, 1.0), (n - 1, 1, 1.0), (1, n - 1, 1.0), (n - 1, n - 1, 1.0)] {
                sum += k * out[(z + dz) % n * n + (x + dx) % n].clamp(own - 0.2, own + 0.2);
            }
            *e = sum / 16.0;
        }
        even
    }

    /// The fine sand that the wind tears off the crests: for every point how thick it hangs there
    /// (about 1 right behind a sharp crest in a storm) and how high its middle is, metres.
    pub fn plumes(&self, wind: Blow) -> Vec<[f32; 2]> {
        let (n, w) = (self.n, Way::new(wind));
        let step = self.cell * w.step;
        let (keep, fall) = ((-step / 26.0).exp(), 0.09 * step);
        let mut out = vec![[0.0; 2]; n * n];
        let mut last = vec![[0.0f32, f32::MIN]; n];
        let mut now = last.clone();
        for line in (n / 2..2 * n).map(|k| k % n) {
            for (j, v) in now.iter_mut().enumerate() {
                let at = j as f32 - w.side;
                let (lo, f) = (at.floor(), at - at.floor());
                let (a, b) = (last[(lo as i32).rem_euclid(n as i32) as usize], last[(lo as i32 + 1).rem_euclid(n as i32) as usize]);
                let thick = (a[0] * (1.0 - f) + b[0] * f) * keep;
                // the height goes with whatever carries most of it
                let (p, q) = (a[0] * (1.0 - f) + 1e-6, b[0] * f + 1e-6);
                let mut high = (a[1].max(-1e3) * p + b[1].max(-1e3) * q) / (p + q) - fall;
                let i = w.at(n, line, j);
                let ground = self.ground(i);
                // sand leaves the ground where the push drops away in front of the wind
                let next = w.at(n, (line + 1) % n, j);
                let edge = ((self.pocket[next] - self.ground(next)) / (0.3 * self.cell)).clamp(0.0, 1.0) * (1.0 - ((self.pocket[i] - ground) / (0.3 * self.cell)).clamp(0.0, 1.0));
                let fresh = edge * (self.air[i] * 0.45).min(1.3);
                if fresh > thick {
                    high = ground + 0.15;
                }
                *v = [thick.max(fresh), high.max(ground)];
                out[i] = *v;
            }
            std::mem::swap(&mut last, &mut now);
        }
        out
    }

    /// The wind's push on hill and pocket together.
    fn find_push_from(&mut self, wind: Blow, transposed: bool) {
        let n = self.n;
        let pocket_src = if transposed { &self.scratch.t_pocket } else { &self.pocket };
        self.scratch.fft_a.resize(n * n, [0.0; 2]);
        rows(&mut self.scratch.fft_a, n, |z, row| {
            let src = &pocket_src[z * n..(z + 1) * n];
            for (dst, &h) in row.iter_mut().zip(src) {
                *dst = [h, 0.0];
            }
        });
        self.fft.plane(&mut self.scratch.fft_a, &mut self.scratch.fft_spare);
        let (s, c) = (libm::sinf(wind.toward), libm::cosf(wind.toward));
        let k1 = std::f32::consts::TAU / (n as f32 * self.cell);
        let soft = (1.1 * self.cell).powi(2);
        let scale = 1.0 / (n * n) as f32;
        let half = n / 2;
        // Separable Gaussian damping: exp(-(kx^2 + kz^2)*soft) = exp_axis[x] * exp_axis[z].
        self.scratch.k_axis.resize(n, 0.0);
        self.scratch.exp_axis.resize(n, 0.0);
        for i in 0..n {
            let signed = if i < half { i as f32 } else { i as f32 - n as f32 };
            let ki = signed * k1;
            self.scratch.k_axis[i] = ki;
            self.scratch.exp_axis[i] = (-ki * ki * soft).exp();
        }
        let (k_axis, exp_axis) = (&self.scratch.k_axis, &self.scratch.exp_axis);
        rows(&mut self.scratch.fft_a, n, |row_idx, row| {
            if row_idx == half {
                row.fill([0.0; 2]);
                return;
            }
            let k_row = k_axis[row_idx];
            let k_row2 = k_row * k_row;
            let row_scale = scale * exp_axis[row_idx];
            for (col_idx, v) in row.iter_mut().enumerate() {
                if col_idx == half || (row_idx == 0 && col_idx == 0) {
                    *v = [0.0; 2];
                    continue;
                }
                let k_col = k_axis[col_idx];
                let (kx, kz) = if transposed { (k_row, k_col) } else { (k_col, k_row) };
                let inv_k = 1.0 / (k_row2 + k_col * k_col).sqrt();
                let (l, t) = (kx * c + kz * s, kz * c - kx * s);
                let damp = row_scale * exp_axis[col_idx] * inv_k;
                // along: (A + iB sign) l^2/k, across: A l t / k. Both are real fields, so the
                // second travels as the imaginary part of the first.
                let re = RISE * l * l * damp;
                let im = (LEAD * l * l.abs() + RISE * l * t) * damp;
                *v = [v[0] * re - v[1] * im, -(v[0] * im + v[1] * re)];
            }
        });
        self.fft.plane(&mut self.scratch.fft_a, &mut self.scratch.fft_spare);
        let push_src = &self.scratch.fft_a;
        let push_dst = if transposed {
            self.scratch.t_push.resize(n * n, [0.0; 2]);
            &mut self.scratch.t_push
        } else {
            &mut self.push
        };
        rows(push_dst, n, |z, dst_row| {
            let src_row = &push_src[z * n..(z + 1) * n];
            for (p, v) in dst_row.iter_mut().zip(src_row) {
                // on steep small things the linear answer runs away: ease it off
                let along = v[0] / (1.0 + v[0].abs() * 0.16);
                *p = [(1.0 + along).max(0.0), -v[1] / (1.0 + v[1].abs() * 0.5)];
            }
        });
    }

    /// Takes the sand along the wind, picking up and dropping on the way.
    fn carry_with_ground(&mut self, wind: Blow, dt: f32, have_transposed: bool) {
        let (n, w) = (self.n, Way::new(wind));
        let full = full_flux(wind.speed);
        if full <= 0.0 {
            self.air.iter_mut().for_each(|a| *a *= 0.9);
            return;
        }
        let start = (START / wind.speed).powi(2);
        let norm = 1.0 / (1.0 - start);
        let way = (w.along_x, w.up);
        if way != self.aloft_way {
            // what was in the air at the old edge comes down there
            let old = Way { along_x: self.aloft_way.0, up: self.aloft_way.1, side: 0.0, step: 1.0 };
            for (j, a) in self.aloft.iter_mut().enumerate() {
                let idx = old.at(n, 0, j);
                let ds = std::mem::take(a) / self.cell;
                self.sand[idx] += ds;
                self.scratch.ground[idx] += ds;
            }
            if have_transposed {
                transpose_f32(n, &self.scratch.ground, &mut self.scratch.t_ground);
            }
            self.aloft_way = way;
        }
        // m2 of sand crossing one cell's width in this step, for each unit of flux
        let unit = full * dt / w.step;
        let part = 1.0 - (-self.cell * w.step / self.fill).exp();
        // in still air it drops at once
        let drop = 1.0 - (-self.cell * w.step / (0.45 * self.fill)).exp();
        let sign = if w.along_x == w.up { 1.0 } else { -1.0 };
        let mut now = std::mem::take(&mut self.aloft);
        if w.along_x {
            if !have_transposed {
                transpose_f32(n, &self.scratch.ground, &mut self.scratch.t_ground);
                transpose_f32(n, &self.pocket, &mut self.scratch.t_pocket);
                transpose_c64(n, &self.push, &mut self.scratch.t_push);
            }
            transpose_f32(n, &self.sand, &mut self.scratch.t_sand);
            transpose_f32(n, &self.slid, &mut self.scratch.t_slid);
            self.scratch.t_air.resize(n * n, 0.0);
            let t_pace = if self.pace.is_empty() {
                self.scratch.t_pace.clear();
                &self.scratch.t_pace
            } else {
                transpose_f32(n, &self.pace, &mut self.scratch.t_pace);
                &self.scratch.t_pace
            };
            sweep_carry_row_major(
                n, w.up, self.cell, w.side, sign, start, norm, unit, part, drop,
                &self.scratch.t_ground,
                &mut self.scratch.t_sand,
                &self.scratch.t_pocket,
                &self.scratch.t_push,
                &mut self.scratch.t_air,
                &mut self.scratch.t_slid,
                t_pace,
                &mut now,
                &mut self.scratch.carry_next,
                &mut self.scratch.carry_have,
                &mut self.scratch.carry_lo,
                &mut self.scratch.carry_f,
            );
            transpose_f32(n, &self.scratch.t_sand, &mut self.sand);
            transpose_f32(n, &self.scratch.t_air, &mut self.air);
            transpose_f32(n, &self.scratch.t_slid, &mut self.slid);
        } else {
            sweep_carry_row_major(
                n, w.up, self.cell, w.side, sign, start, norm, unit, part, drop,
                &self.scratch.ground,
                &mut self.sand,
                &self.pocket,
                &self.push,
                &mut self.air,
                &mut self.slid,
                &self.pace,
                &mut now,
                &mut self.scratch.carry_next,
                &mut self.scratch.carry_have,
                &mut self.scratch.carry_lo,
                &mut self.scratch.carry_f,
            );
        }
        self.aloft = now;
    }

    /// Landing grains knock the ones they hit a little downhill, which wears off whatever is only a
    /// cell or two wide.
    fn creep_with_ground(&mut self) {
        let n = self.n;
        self.scratch.change.resize(n * n, 0.0);
        let (ground, sand, air, pace) = (&self.scratch.ground, &self.sand, &self.air, &self.pace);
        let has_pace = !pace.is_empty();
        rows(&mut self.scratch.change, n, |z, row| {
            let (up, here, down) = (if z == 0 { n - 1 } else { z - 1 } * n, z * n, if z + 1 == n { 0 } else { z + 1 } * n);
            if n >= 2 {
                row[0] = creep_cell(
                    here, here + n - 1, here + 1, up, down, up + n - 1, up + 1, down + n - 1, down + 1,
                    ground, sand, air, pace, has_pace,
                );
                for x in 1..n - 1 {
                    let i = here + x;
                    row[x] = creep_cell(
                        i, i - 1, i + 1, up + x, down + x, up + x - 1, up + x + 1, down + x - 1, down + x + 1,
                        ground, sand, air, pace, has_pace,
                    );
                }
                let x = n - 1;
                let i = here + x;
                row[x] = creep_cell(
                    i, i - 1, here, up + x, down + x, up + x - 1, up, down + x - 1, down,
                    ground, sand, air, pace, has_pace,
                );
            } else {
                row[0] = creep_cell(0, 0, 0, 0, 0, 0, 0, 0, 0, ground, sand, air, pace, has_pace);
            }
        });
        // Apply creep change + refresh cached ground in one parallel pass.
        let change = &self.scratch.change;
        let rock = &self.rock;
        let ground = &mut self.scratch.ground;
        let sand = &mut self.sand;
        if n >= 64 {
            let each = n.div_ceil(workers());
            let stride = each * n;
            std::thread::scope(|scope| {
                for (k, (s_band, g_band)) in sand.chunks_mut(stride).zip(ground.chunks_mut(stride)).enumerate() {
                    let off = k * stride;
                    let r_band = &rock[off..off + s_band.len()];
                    let c_band = &change[off..off + s_band.len()];
                    scope.spawn(move || {
                        for ((s, g), (r, c)) in s_band.iter_mut().zip(g_band.iter_mut()).zip(r_band.iter().zip(c_band)) {
                            let ns = (*s + c).max(0.0);
                            *s = ns;
                            *g = r + ns;
                        }
                    });
                }
            });
        } else {
            for ((s, g), (r, c)) in sand.iter_mut().zip(ground.iter_mut()).zip(rock.iter().zip(change)) {
                let ns = (*s + c).max(0.0);
                *s = ns;
                *g = r + ns;
            }
        }
    }

    /// Lets sand slide wherever it stands too steep, `times` times over.
    pub fn slide(&mut self, times: usize) {
        fill_ground(&mut self.scratch.ground, &self.rock, &self.sand);
        slide_team(
            self.n,
            self.cell,
            &self.rock,
            &mut self.sand,
            &mut self.scratch.ground,
            &mut self.slid,
            &self.pace,
            &mut self.scratch.change,
            1,
            times,
            None,
        );
    }

    /// Steepest slope anywhere that sand lies, as a tangent.
    pub fn steepest(&self) -> f32 {
        let n = self.n;
        let inv_cell = 1.0 / self.cell;
        let has_pace = !self.pace.is_empty();
        let mut worst = 0.0f32;
        for z in 0..n {
            let here = z * n;
            let dn = if z + 1 == n { 0 } else { z + 1 } * n;
            for x in 0..n {
                let i = here + x;
                if has_pace && self.pace[i] < 0.5 {
                    continue;
                }
                let gi = self.rock[i] + self.sand[i];
                let si = self.sand[i];
                let rx = here + if x + 1 == n { 0 } else { x + 1 };
                let dx = gi - (self.rock[rx] + self.sand[rx]);
                if (if dx > 0.0 { si } else { self.sand[rx] }) > 0.05 {
                    worst = worst.max(dx.abs() * inv_cell);
                }
                let dz_i = dn + x;
                let dz = gi - (self.rock[dz_i] + self.sand[dz_i]);
                if (if dz > 0.0 { si } else { self.sand[dz_i] }) > 0.05 {
                    worst = worst.max(dz.abs() * inv_cell);
                }
            }
        }
        worst
    }
}

/// How much harder the wind presses on a rise, and how far its push runs ahead of the ground.
const RISE: f32 = 3.4;
const LEAD: f32 = 2.0;

fn between(line: &[f32], at: f32) -> f32 {
    let n = line.len() as i32;
    let (lo, f) = (at.floor(), at - at.floor());
    let i = (lo as i32).rem_euclid(n);
    let j = if i + 1 == n { 0 } else { i + 1 };
    line[i as usize] * (1.0 - f) + line[j as usize] * f
}

#[cfg(test)]
mod tests;
