// SPDX-License-Identifier: MPL-2.0
#![forbid(unsafe_code)]
//! Chart packing by occupancy masks.
//!
//! Charts are drawn into a cell grid, so a small chart can sit in the hollow
//! of a C or inside a ring. The mask covers every cell a chart touches, and
//! the occupied area grows by every cell nearer than the gap. The gap in
//! final texels therefore holds by construction. A row of cells is a row of
//! bits, and all horizontal positions are tested at once.

use rayon::prelude::*;

/// What to pack, in metres.
pub(crate) struct PackChart {
    pub tris: Vec<[[f64; 2]; 3]>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PackRequest {
    pub resolution: u32,
    pub gap_px: u32,
    pub border_px: u32,
    /// Orientations tried per chart over a full turn.
    pub rotations: u32,
    pub pages: u32,
    /// `None`: the largest density at which everything fits.
    pub px_per_m: Option<f64>,
}

/// Pixel position is `rotate(p, cos, sin) * density + offset`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Spot {
    pub page: u32,
    pub cos: f64,
    pub sin: f64,
    pub offset: [f64; 2],
}

impl Spot {
    pub fn apply(&self, p: [f64; 2], px_per_m: f64) -> [f64; 2] {
        [
            (self.cos * p[0] - self.sin * p[1]) * px_per_m + self.offset[0],
            (self.sin * p[0] + self.cos * p[1]) * px_per_m + self.offset[1],
        ]
    }
}

pub(crate) struct Packing {
    pub px_per_m: f64,
    /// `None` = did not fit (fixed density only).
    pub spots: Vec<Option<Spot>>,
}

/// Grids larger than this cost more time than they gain in fill.
const MAX_CELLS: u32 = 1024;

struct Grid {
    /// Pixels per cell.
    cell: f64,
    /// Usable cells per side.
    side: usize,
    words: usize,
    /// How far, in cells, the occupied area grows per row distance.
    reach: Vec<usize>,
}

impl Grid {
    fn new(r: &PackRequest) -> Self {
        let mut cell = (r.gap_px / 4).max(1);
        while r.resolution / cell > MAX_CELLS {
            cell *= 2;
        }
        let side = (r.resolution.saturating_sub(2 * r.border_px) / cell) as usize;
        let c = f64::from(cell);
        let gap = f64::from(r.gap_px);
        // Cells whose squares are nearer than the gap.
        let mut reach = Vec::new();
        for dy in 0.. {
            let y = c * f64::from((dy as u32).saturating_sub(1));
            if y >= gap {
                break;
            }
            let x = (gap * gap - y * y).sqrt();
            let mut dx = 0;
            while c * (dx as f64) < x {
                dx += 1;
            }
            reach.push(dx);
        }
        if reach.is_empty() {
            reach.push(0);
        }
        Self {
            cell: c,
            side,
            words: side.div_ceil(64),
            reach,
        }
    }
}

/// A chart drawn in one orientation: spans `[first, last]` of touched cells.
struct Mask {
    w: usize,
    h: usize,
    rows: Vec<Vec<(u32, u32)>>,
    cos: f64,
    sin: f64,
    lo: [f64; 2],
}

fn draw(tris: &[[[f64; 2]; 3]], angle: f64, scale: f64, grid: &Grid) -> Mask {
    // Quarter turns stay exact.
    let (sin, cos) = angle.sin_cos();
    let clean = |x: f64| if x.abs() < 1e-12 { 0.0 } else { x };
    let (sin, cos) = (clean(sin), clean(cos));
    let turn = |p: &[f64; 2]| {
        [
            (cos * p[0] - sin * p[1]) * scale,
            (sin * p[0] + cos * p[1]) * scale,
        ]
    };
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in tris.iter().flatten().map(turn) {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let count = |k: usize| (((hi[k] - lo[k]) / grid.cell - 1e-6).ceil()).max(1.0) as usize;
    let (w, h) = (count(0), count(1));
    // One bit per cell; the runs of set bits are the spans.
    let words = w.div_ceil(64);
    let mut bits = vec![0u64; words * h];
    for t in tris {
        let q = [0, 1, 2].map(|k| {
            let p = turn(&t[k]);
            [(p[0] - lo[0]) / grid.cell, (p[1] - lo[1]) / grid.cell]
        });
        let y0 = q.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let y1 = q.iter().map(|p| p[1]).fold(0.0, f64::max);
        let last = ((y1 - 1e-6).max(0.0) as usize).min(h - 1);
        for (y, row) in bits
            .chunks_exact_mut(words)
            .enumerate()
            .take(last + 1)
            .skip((y0 + 1e-6) as usize)
        {
            // x range of the triangle inside this band.
            let (a, b) = (y as f64, y as f64 + 1.0);
            let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
            for k in 0..3 {
                let (p, r) = (q[k], q[(k + 1) % 3]);
                if p[1] >= a && p[1] <= b {
                    x0 = x0.min(p[0]);
                    x1 = x1.max(p[0]);
                }
                for c in [a, b] {
                    if (p[1] < c) != (r[1] < c) {
                        let x = p[0] + (c - p[1]) / (r[1] - p[1]) * (r[0] - p[0]);
                        x0 = x0.min(x);
                        x1 = x1.max(x);
                    }
                }
            }
            if x0 <= x1 {
                let first = ((x0 + 1e-6).max(0.0) as usize).min(w - 1) as u32;
                let end = ((x1 - 1e-6).max(0.0) as usize).min(w - 1) as u32;
                set_run(row, first as usize, end.max(first) as usize);
            }
        }
    }
    let rows = bits.chunks_exact(words).map(runs).collect();
    Mask {
        w,
        h,
        rows,
        cos,
        sin,
        lo,
    }
}

/// Sets the bits `a..=b`.
fn set_run(row: &mut [u64], a: usize, b: usize) {
    for i in a / 64..=b / 64 {
        let mut v = u64::MAX;
        if i == a / 64 {
            v &= u64::MAX << (a % 64);
        }
        if i == b / 64 {
            v &= u64::MAX >> (63 - b % 64);
        }
        row[i] |= v;
    }
}

/// Runs `[first, last]` of set bits.
fn runs(row: &[u64]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (i, w) in row.iter().enumerate() {
        let (mut v, base) = (*w, 64 * i as u32);
        while v != 0 {
            let a = v.trailing_zeros();
            let n = (v >> a).trailing_ones();
            let (first, last) = (base + a, base + a + n - 1);
            match out.last_mut() {
                Some(l) if l.1 + 1 == first => l.1 = last,
                _ => out.push((first, last)),
            }
            v &= u64::MAX.checked_shl(a + n).unwrap_or(0);
        }
    }
    out
}

/// `out |= row >> by`.
fn or_shifted(out: &mut [u64], row: &[u64], by: usize) {
    let (w, b) = (by / 64, by % 64);
    for i in 0..out.len().saturating_sub(w) {
        let mut v = row[i + w] >> b;
        if b > 0 && i + w + 1 < row.len() {
            v |= row[i + w + 1] << (64 - b);
        }
        out[i] |= v;
    }
}

struct Page {
    bits: Vec<u64>,
    /// Longest free run of every row: rules most rows out in one look.
    free: Vec<u32>,
}

/// Longest run of zeros in the first `side` bits.
fn longest_free(row: &[u64], side: usize) -> u32 {
    let (mut best, mut run) = (0u32, 0u32);
    for (i, w) in row.iter().enumerate() {
        let bits = (side - 64 * i).min(64) as u32;
        let mut v = *w;
        let mut left = bits;
        if v == 0 {
            run += bits;
            continue;
        }
        while left > 0 {
            let z = v.trailing_zeros().min(left);
            run += z;
            best = best.max(run);
            left -= z;
            if left == 0 {
                break;
            }
            v = v.checked_shr(z).unwrap_or(0);
            run = 0;
            let o = v.trailing_ones().min(left);
            left -= o;
            v = v.checked_shr(o).unwrap_or(0);
        }
    }
    best.max(run)
}

struct Scratch {
    blocked: Vec<u64>,
    smear: Vec<u64>,
    copy: Vec<u64>,
}

impl Page {
    /// Lowest, then leftmost place for `m`, below top edge `limit`.
    fn find(&self, m: &Mask, g: &Grid, limit: usize, s: &mut Scratch) -> Option<(usize, usize)> {
        if m.w > g.side || m.h > g.side {
            return None;
        }
        let xs = g.side - m.w + 1;
        let full = |b: &[u64]| {
            let (w, r) = (xs / 64, xs % 64);
            b[..w].iter().all(|v| *v == u64::MAX)
                && (r == 0 || b[w] & ((1 << r) - 1) == (1 << r) - 1)
        };
        // Middle rows first: they are the widest and rule out most places.
        let mut order: Vec<usize> = (0..m.h).collect();
        order.sort_by_key(|r| Reverse(m.rows[*r].iter().map(|s| s.1 - s.0 + 1).sum::<u32>()));
        let need: Vec<(usize, u32)> = order
            .iter()
            .map(|&r| {
                (
                    r,
                    m.rows[r].iter().map(|s| s.1 - s.0 + 1).max().unwrap_or(0),
                )
            })
            .collect();
        let mut y = 0;
        'y: while y + m.h <= g.side && y + m.h < limit {
            if need.iter().any(|(r, n)| self.free[y + r] < *n) {
                y += 1;
                continue;
            }
            s.blocked.fill(0);
            for &r in &order {
                let row = &self.bits[(y + r) * g.words..(y + r + 1) * g.words];
                if row.iter().all(|v| *v == 0) {
                    continue;
                }
                for &(a, b) in &m.rows[r] {
                    // smear = OR of row >> i for i in 0..n, by doubling.
                    let n = (b - a + 1) as usize;
                    s.smear.copy_from_slice(row);
                    let mut have = 1;
                    while have < n {
                        let by = have.min(n - have);
                        s.copy.copy_from_slice(&s.smear);
                        or_shifted(&mut s.smear, &s.copy, by);
                        have += by;
                    }
                    or_shifted(&mut s.blocked, &s.smear, a as usize);
                }
                if full(&s.blocked) {
                    y += 1;
                    continue 'y;
                }
            }
            for (i, v) in s.blocked.iter().enumerate() {
                if *v != u64::MAX {
                    let x = 64 * i + v.trailing_ones() as usize;
                    if x < xs {
                        return Some((x, y));
                    }
                    break;
                }
            }
            y += 1;
        }
        None
    }

    fn fill(&mut self, m: &Mask, x: usize, y: usize, g: &Grid) {
        for (r, row) in m.rows.iter().enumerate() {
            for (dy, dx) in g.reach.iter().enumerate() {
                for (k, yy) in [(y + r).checked_sub(dy), Some(y + r + dy)]
                    .into_iter()
                    .enumerate()
                {
                    let Some(yy) = yy.filter(|v| *v < g.side && (k == 0 || dy > 0)) else {
                        continue;
                    };
                    let line = &mut self.bits[yy * g.words..(yy + 1) * g.words];
                    for s in row {
                        let a = (x + s.0 as usize).saturating_sub(*dx);
                        let b = (x + s.1 as usize + dx).min(g.side - 1);
                        set_run(line, a, b);
                    }
                }
            }
        }
        let far = g.reach.len() - 1;
        for yy in y.saturating_sub(far)..(y + m.h + far).min(g.side) {
            self.free[yy] = longest_free(&self.bits[yy * g.words..(yy + 1) * g.words], g.side);
        }
    }
}

use std::cmp::Reverse;

/// Turn that gives the smallest box around the chart, longer side along x.
fn best_turn(tris: &[[[f64; 2]; 3]]) -> f64 {
    let mut p: Vec<[f64; 2]> = tris.iter().flatten().copied().collect();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    p.dedup();
    let side = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull: Vec<[f64; 2]> = Vec::new();
    for pass in 0..2 {
        let base = hull.len();
        let walk: Vec<[f64; 2]> = if pass == 0 {
            p.clone()
        } else {
            p.iter().rev().copied().collect()
        };
        for q in walk {
            while hull.len() >= base + 2
                && side(hull[hull.len() - 2], hull[hull.len() - 1], q) <= 0.0
            {
                hull.pop();
            }
            hull.push(q);
        }
        hull.pop();
    }
    let mut best = (f64::INFINITY, 0.0);
    for i in 0..hull.len() {
        let (a, b) = (hull[i], hull[(i + 1) % hull.len()]);
        let t = -(b[1] - a[1]).atan2(b[0] - a[0]);
        let (s, c) = t.sin_cos();
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for q in &hull {
            let r = [c * q[0] - s * q[1], s * q[0] + c * q[1]];
            for k in 0..2 {
                lo[k] = lo[k].min(r[k]);
                hi[k] = hi[k].max(r[k]);
            }
        }
        let (w, h) = (hi[0] - lo[0], hi[1] - lo[1]);
        // Equal boxes keep the first edge, whatever the round-off says.
        if w * h < best.0 * (1.0 - 1e-6) {
            best = (
                w * h,
                if h > w {
                    t + std::f64::consts::FRAC_PI_2
                } else {
                    t
                },
            );
        }
    }
    best.1
}

/// Masks of every chart in every orientation at one density.
fn draw_all(
    charts: &[PackChart],
    turns: &[f64],
    scale: f64,
    r: &PackRequest,
    g: &Grid,
) -> Vec<Vec<Mask>> {
    let n = r.rotations.max(1);
    charts
        .par_iter()
        .zip(turns)
        .map(|(c, turn)| {
            (0..n)
                .into_par_iter()
                .with_min_len(if c.tris.len() < 1000 { n as usize } else { 1 })
                .map(|k| {
                    let a = std::f64::consts::TAU * f64::from(k) / f64::from(n);
                    draw(&c.tris, turn + a, scale, g)
                })
                .collect()
        })
        .collect()
}

fn place(
    drawn: &[Vec<Mask>],
    order: &[usize],
    r: &PackRequest,
    g: &Grid,
    need_all: bool,
) -> Option<Vec<Option<Spot>>> {
    let empty = || Page {
        bits: vec![0; g.side * g.words],
        free: vec![g.side as u32; g.side],
    };
    let mut pages = vec![empty()];
    let mut spots = vec![None; drawn.len()];
    let border = f64::from(r.border_px);
    let mut s = Scratch {
        blocked: vec![0; g.words],
        smear: vec![0; g.words],
        copy: vec![0; g.words],
    };
    for &i in order {
        let masks = &drawn[i];
        let mut page = 0;
        while spots[i].is_none() && page < r.pages as usize {
            if page == pages.len() {
                pages.push(empty());
            }
            let mut best: Option<(usize, usize, usize, usize)> = None;
            for (k, m) in masks.iter().enumerate() {
                let limit = best.map_or(usize::MAX, |b| b.0);
                if let Some((x, y)) = pages[page].find(m, g, limit, &mut s) {
                    best = Some((y + m.h, x, y, k));
                }
            }
            if let Some((_, x, y, k)) = best {
                let m = &masks[k];
                pages[page].fill(m, x, y, g);
                spots[i] = Some(Spot {
                    page: page as u32,
                    cos: m.cos,
                    sin: m.sin,
                    offset: [
                        border + x as f64 * g.cell - m.lo[0],
                        border + y as f64 * g.cell - m.lo[1],
                    ],
                });
            }
            page += 1;
        }
        if need_all && spots[i].is_none() {
            return None;
        }
    }
    Some(spots)
}

/// Packs the charts, or `None` if they do not fit even at a tiny density.
pub(crate) fn pack(charts: &[PackChart], r: &PackRequest) -> Option<Packing> {
    let g = Grid::new(r);
    if g.side == 0 {
        return None;
    }
    if charts.is_empty() {
        return Some(Packing {
            px_per_m: r.px_per_m.unwrap_or(1.0),
            spots: Vec::new(),
        });
    }
    let info: Vec<(f64, f64, f64)> = charts
        .par_iter()
        .map(|c| {
            let turn = best_turn(&c.tris);
            let area: f64 = c
                .tris
                .iter()
                .map(|t| {
                    0.5 * ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1])
                        - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]))
                        .abs()
                })
                .sum();
            let (sin, cos) = turn.sin_cos();
            let y = |p: &[f64; 2]| sin * p[0] + cos * p[1];
            let (lo, hi) = c
                .tris
                .iter()
                .flatten()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |a, p| {
                    (a.0.min(y(p)), a.1.max(y(p)))
                });
            (turn, area, hi - lo)
        })
        .collect();
    let turns: Vec<f64> = info.iter().map(|i| i.0).collect();
    // Two orders: by area, and by the short side of the box.
    let mut orders: Vec<Vec<usize>> = [0, 1]
        .into_iter()
        .map(|by| {
            let mut o: Vec<usize> = (0..charts.len()).collect();
            let key = |i: usize| if by == 0 { info[i].1 } else { info[i].2 };
            o.sort_by(|a, b| (key(*b) as f32).total_cmp(&(key(*a) as f32)).then(a.cmp(b)));
            o
        })
        .collect();
    orders.dedup();
    if let Some(scale) = r.px_per_m {
        let spots = place(
            &draw_all(charts, &turns, scale, r, &g),
            &orders[0],
            r,
            &g,
            false,
        )?;
        return Some(Packing {
            px_per_m: scale,
            spots,
        });
    }
    let area: f64 = info.iter().map(|i| i.1).sum();
    let room = (g.side as f64 * g.cell).powi(2) * f64::from(r.pages);
    let top = if area > 0.0 {
        (room / area).sqrt()
    } else {
        1.0
    };
    // The best of several densities at a time, then a finer look above it.
    let mut good: Option<(f64, Vec<Option<Spot>>)> = None;
    let mut scan = |list: &[f64]| -> Option<usize> {
        let drawn: Vec<_> = list
            .par_iter()
            .map(|s| draw_all(charts, &turns, *s, r, &g))
            .collect();
        let jobs: Vec<(usize, usize)> = (0..list.len())
            .flat_map(|i| (0..orders.len()).map(move |o| (i, o)))
            .collect();
        let found = jobs
            .into_par_iter()
            .find_map_first(|(i, o)| place(&drawn[i], &orders[o], r, &g, true).map(|s| (i, s)))?;
        good = Some((list[found.0], found.1));
        Some(found.0)
    };
    let mut high = top;
    let mut low = None;
    for _ in 0..12 {
        let list: Vec<f64> = (1..=4).map(|k| high * 0.9f64.powi(k)).collect();
        if let Some(i) = scan(&list) {
            low = Some((list[i], if i == 0 { high } else { list[i - 1] }));
            break;
        }
        high = list[3];
        if charts.len() > 500 {
            high *= 0.8;
        }
    }
    let (lo, hi) = low?;
    let steps: Vec<f64> = (1..6)
        .rev()
        .map(|k| lo + (hi - lo) * f64::from(k) / 6.0)
        .collect();
    scan(&steps);
    good.map(|(px_per_m, spots)| Packing { px_per_m, spots })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn quads(list: &[[f64; 4]]) -> PackChart {
        let tris = list
            .iter()
            .flat_map(|q| {
                let [x, y, w, h] = *q;
                [
                    [[x, y], [x + w, y], [x + w, y + h]],
                    [[x, y], [x + w, y + h], [x, y + h]],
                ]
            })
            .collect();
        PackChart { tris }
    }

    /// 200 charts, 30 percent of them L and C shapes.
    pub(crate) fn mixed() -> Vec<PackChart> {
        let mut seed = 7u64;
        let mut rnd = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as f64 / f64::from(1u32 << 31)
        };
        (0..200)
            .map(|i| {
                let (w, h) = (0.3 + 1.2 * rnd(), 0.3 + 1.2 * rnd());
                let t = 0.35;
                match i % 10 {
                    0 | 1 => quads(&[[0.0, 0.0, w, h * t], [0.0, h * t, w * t, h * (1.0 - t)]]),
                    2 => quads(&[
                        [0.0, 0.0, w, h * 0.25],
                        [0.0, h * 0.25, w * t, h * 0.5],
                        [0.0, h * 0.75, w, h * 0.25],
                    ]),
                    _ => quads(&[[0.0, 0.0, w, h]]),
                }
            })
            .collect()
    }

    fn segment_gap(a: &[[f64; 2]; 3], b: &[[f64; 2]; 3]) -> f64 {
        let point = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
            let d = [r[0] - q[0], r[1] - q[1]];
            let l = d[0] * d[0] + d[1] * d[1];
            let t = (((p[0] - q[0]) * d[0] + (p[1] - q[1]) * d[1]) / l.max(1e-30)).clamp(0.0, 1.0);
            (p[0] - q[0] - t * d[0]).hypot(p[1] - q[1] - t * d[1])
        };
        let mut best = f64::INFINITY;
        for i in 0..3 {
            for k in 0..3 {
                best = best.min(point(a[i], b[k], b[(k + 1) % 3])).min(point(
                    b[i],
                    a[k],
                    a[(k + 1) % 3],
                ));
            }
        }
        best
    }

    /// Fill of the page and the smallest distance between two charts, px.
    pub(crate) fn check(charts: &[PackChart], p: &Packing, res: f64) -> (f64, f64) {
        let placed: Vec<Vec<[[f64; 2]; 3]>> = charts
            .iter()
            .zip(&p.spots)
            .map(|(c, s)| {
                let s = s.unwrap();
                c.tris
                    .iter()
                    .map(|t| t.map(|q| s.apply(q, p.px_per_m)))
                    .collect()
            })
            .collect();
        let all: Vec<_> = placed.iter().flatten().copied().collect();
        assert_eq!(crate::uv_quality::overlap_area(&all), 0.0);
        assert!(
            all.iter()
                .flatten()
                .flatten()
                .all(|v| (-1e-6..=res + 1e-6).contains(v))
        );
        let area: f64 = all
            .iter()
            .map(|t| {
                0.5 * ((t[1][0] - t[0][0]) * (t[2][1] - t[0][1])
                    - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]))
                    .abs()
            })
            .sum();
        let mut gap = f64::INFINITY;
        for (i, a) in placed.iter().enumerate() {
            for b in &placed[i + 1..] {
                for s in a {
                    for t in b {
                        gap = gap.min(segment_gap(s, t));
                    }
                }
            }
        }
        (area / (res * res), gap)
    }

    pub(crate) const REQUEST: PackRequest = PackRequest {
        resolution: 2048,
        gap_px: 8,
        border_px: 4,
        rotations: 4,
        pages: 1,
        px_per_m: None,
    };

    #[test]
    fn uv_pack_200_mixed_charts_fill_three_quarters_with_a_true_8px_gap() {
        let charts = mixed();
        let t = std::time::Instant::now();
        let p = pack(&charts, &REQUEST).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let (fill, gap) = check(&charts, &p, 2048.0);
        println!("fill {fill:.4} gap {gap:.3} px in {ms:.0} ms");
        assert!(gap >= 8.0 - 1e-6, "gap {gap}");
        assert!(fill >= 0.75, "fill {fill}");
    }

    #[test]
    fn uv_pack_uses_the_hole_of_a_frame() {
        let frame = quads(&[
            [0.0, 0.0, 10.0, 1.0],
            [0.0, 9.0, 10.0, 1.0],
            [0.0, 1.0, 1.0, 8.0],
            [9.0, 1.0, 1.0, 8.0],
        ]);
        let charts = [frame, quads(&[[0.0, 0.0, 7.0, 7.0]])];
        let p = pack(&charts, &REQUEST).unwrap();
        // Side by side the page would hold 2048 / 17 px per metre at most.
        assert!(p.px_per_m > 190.0, "{}", p.px_per_m);
        check(&charts, &p, 2048.0);
    }

    #[test]
    fn uv_pack_fixed_density_reports_what_does_not_fit() {
        let charts: Vec<PackChart> = (0..5).map(|_| quads(&[[0.0, 0.0, 1.0, 1.0]])).collect();
        let mut r = REQUEST;
        r.px_per_m = Some(1000.0);
        let p = pack(&charts, &r).unwrap();
        assert_eq!(p.spots.iter().flatten().count(), 4);
        r.pages = 2;
        let p = pack(&charts, &r).unwrap();
        assert_eq!(p.spots[4].unwrap().page, 1);
    }
}
