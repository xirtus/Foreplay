// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Follows any point of a picture through a film, in plain Rust.
//!
//! This runs Google DeepMind's `BootsTAPIR` (Doersch and others 2024, arXiv
//! 2402.00847; TAPIR: Doersch and others 2023, arXiv 2306.08637). Mirrors
//! `TAPIR.forward` (tapnet/torch/tapir_model.py, Apache 2.0). It looks at every
//! picture once ([`Net::look`]), which is the slow part, and then follows as
//! many points as one likes from those looks ([`Net::follow`]).

use crate::weights::{Table, Tables};
use gemm::{Parallelism, gemm};
use rayon::prelude::*;

/// Pictures are squares of this many pixels.
pub const SIDE: usize = 512;

/// The size the first rough search is done at. Positions are kept in it.
const SMALL: usize = 256;
const HIGH: usize = 128;
const LOW: usize = 256;
const WIDE: usize = 512;
const ROUNDS: usize = 4;

/// A stack of square maps, the channel first.
#[derive(Clone, Debug)]
struct Map {
    c: usize,
    side: usize,
    v: Vec<f32>,
}

/// A map with the channel last, which is how points are read from it.
#[derive(Clone, Debug)]
struct Grid {
    c: usize,
    side: usize,
    v: Vec<f32>,
}

/// `out = a * b`, all row by row: `a` is m x k, `b` is k x n.
fn times(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], out: &mut [f32]) {
    assert!(a.len() == m * k && b.len() == k * n && out.len() == m * n);
    let (n_, k_) = (n.cast_signed(), k.cast_signed());
    // SAFETY: the three slices hold exactly the matrices described, as just
    // checked, and `out` is borrowed alone.
    unsafe {
        gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            n_,
            false,
            a.as_ptr(),
            1,
            k_,
            b.as_ptr(),
            1,
            n_,
            0.0,
            1.0,
            false,
            false,
            false,
            Parallelism::None,
        );
    }
}

#[derive(Debug)]
struct Conv {
    size: usize,
    step: usize,
    /// Empty pixels before the first one; what is needed after the last
    /// follows from the size of the result.
    pad: usize,
    c: [usize; 2],
    w: Vec<f32>,
    /// The same, made ready for [`Conv::quick`].
    ready: Vec<f32>,
    bias: Vec<f32>,
}

/// Turns 6 x 6 pixels, the taps and the result for [`Conv::quick`].
const PIXELS: [[f32; 6]; 6] = [
    [4.0, 0.0, -5.0, 0.0, 1.0, 0.0],
    [0.0, -4.0, -4.0, 1.0, 1.0, 0.0],
    [0.0, 4.0, -4.0, -1.0, 1.0, 0.0],
    [0.0, -2.0, -1.0, 2.0, 1.0, 0.0],
    [0.0, 2.0, -1.0, -2.0, 1.0, 0.0],
    [0.0, 4.0, 0.0, -5.0, 0.0, 1.0],
];
const TAPS: [[f32; 3]; 6] = [
    [1.0 / 4.0, 0.0, 0.0],
    [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
    [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
    [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
    [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
    [0.0, 0.0, 1.0],
];
const RESULT: [[f32; 6]; 4] = [
    [1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
    [0.0, 1.0, -1.0, 2.0, -2.0, 0.0],
    [0.0, 1.0, 1.0, 4.0, 4.0, 0.0],
    [0.0, 1.0, -1.0, 8.0, -8.0, 1.0],
];

/// `m * x * m^T`.
fn turned<const A: usize, const B: usize>(m: &[[f32; B]; A], x: &[[f32; B]; B]) -> [[f32; A]; A] {
    let half: [[f32; B]; A] =
        std::array::from_fn(|i| std::array::from_fn(|j| (0..B).map(|k| m[i][k] * x[k][j]).sum()));
    std::array::from_fn(|i| std::array::from_fn(|j| (0..B).map(|k| half[i][k] * m[j][k]).sum()))
}

impl Conv {
    fn new(w: Table, step: usize, pad: usize, bias: Vec<f32>) -> Self {
        let (c, size) = ([w.shape[1], w.shape[0]], w.shape[2]);
        let mut ready = Vec::new();
        if size == 3 && step == 1 {
            let each = c[0] * c[1];
            ready = vec![0.0; 36 * each];
            for (i, w) in w.data.as_chunks::<9>().0.iter().enumerate() {
                let t = turned(
                    &TAPS,
                    &std::array::from_fn(|y| std::array::from_fn(|x| w[y * 3 + x])),
                );
                for (k, v) in t.as_flattened().iter().enumerate() {
                    ready[k * each + i] = *v;
                }
            }
        }
        Self {
            size,
            step,
            pad,
            c,
            w: w.data,
            ready,
            bias,
        }
    }

    fn run(&self, x: &Map) -> Map {
        assert_eq!(x.c, self.c[0]);
        if self.ready.is_empty() || !x.side.is_multiple_of(4) {
            self.plain(x)
        } else {
            self.quick(x)
        }
    }

    /// Winograd's way, F(4 x 4, 3 x 3): four times fewer products for the same
    /// result (Lavin and Gray 2015, arXiv 1509.09308).
    fn quick(&self, x: &Map) -> Map {
        let ([cin, cout], side) = (self.c, x.side);
        let mut out = Map {
            c: cout,
            side,
            v: vec![0.0; cout * side * side],
        };
        let across = side / 4;
        let all = across * across;
        let most = 64;
        let mut laid = vec![0.0; 36 * cin * most];
        let mut part = vec![0.0; 36 * cout * most];
        for from in (0..all).step_by(most) {
            let n = most.min(all - from);
            for c in 0..cin {
                let ch = &x.v[c * side * side..][..side * side];
                for t in 0..n {
                    let (left, top) = ((from + t) % across * 4, (from + t) / across * 4);
                    let mut six = [[0.0; 6]; 6];
                    for (dy, row) in six.iter_mut().enumerate() {
                        let y = (top + dy).wrapping_sub(1);
                        if y >= side {
                            continue;
                        }
                        let line = &ch[y * side..][..side];
                        for (dx, v) in row.iter_mut().enumerate() {
                            *v = line
                                .get((left + dx).wrapping_sub(1))
                                .copied()
                                .unwrap_or(0.0);
                        }
                    }
                    for (k, v) in turned(&PIXELS, &six).as_flattened().iter().enumerate() {
                        laid[(k * cin + c) * n + t] = *v;
                    }
                }
            }
            for k in 0..36 {
                times(
                    cout,
                    cin,
                    n,
                    &self.ready[k * cin * cout..][..cin * cout],
                    &laid[k * cin * n..][..cin * n],
                    &mut part[k * cout * n..][..cout * n],
                );
            }
            for c in 0..cout {
                let bias = self.bias.get(c).copied().unwrap_or(0.0);
                let ch = &mut out.v[c * side * side..][..side * side];
                for t in 0..n {
                    let (left, top) = ((from + t) % across * 4, (from + t) / across * 4);
                    let six = std::array::from_fn(|i| {
                        std::array::from_fn(|j| part[((i * 6 + j) * cout + c) * n + t])
                    });
                    for (dy, row) in turned(&RESULT, &six).iter().enumerate() {
                        for (to, v) in ch[(top + dy) * side + left..][..4].iter_mut().zip(row) {
                            *to = v + bias;
                        }
                    }
                }
            }
        }
        out
    }

    fn plain(&self, x: &Map) -> Map {
        let [cin, cout] = self.c;
        let side = x.side / self.step;
        let mut out = Map {
            c: cout,
            side,
            v: vec![0.0; cout * side * side],
        };
        let taps = cin * self.size * self.size;
        // A few rows at a time, so that what is multiplied stays in the cache.
        let rows = (2048 / side).clamp(1, side);
        let (mut laid, mut part) = (Vec::new(), Vec::new());
        for top in (0..side).step_by(rows) {
            let n = rows.min(side - top) * side;
            laid.clear();
            laid.resize(taps * n, 0.0);
            for (t, line) in laid.chunks_exact_mut(n).enumerate() {
                let (ch, dy, dx) = (
                    t / (self.size * self.size),
                    t / self.size % self.size,
                    t % self.size,
                );
                let from = &x.v[ch * x.side * x.side..][..x.side * x.side];
                for (row, line) in line.chunks_exact_mut(side).enumerate() {
                    let y = ((top + row) * self.step + dy).wrapping_sub(self.pad);
                    if y >= x.side {
                        continue;
                    }
                    let from = &from[y * x.side..][..x.side];
                    for (col, to) in line.iter_mut().enumerate() {
                        if let Some(v) = from.get((col * self.step + dx).wrapping_sub(self.pad)) {
                            *to = *v;
                        }
                    }
                }
            }
            part.clear();
            part.resize(cout * n, 0.0);
            times(cout, taps, n, &self.w, &laid, &mut part);
            for (ch, part) in part.chunks_exact(n).enumerate() {
                let bias = self.bias.get(ch).copied().unwrap_or(0.0);
                for (to, v) in out.v[(ch * side + top) * side..][..n].iter_mut().zip(part) {
                    *to = v + bias;
                }
            }
        }
        out
    }
}

/// Makes every channel even over the picture, then scales it.
#[derive(Debug)]
struct Even {
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Even {
    /// With the negative part cut off after it, as it always is here.
    fn run(&self, x: &Map) -> Map {
        let n = x.side * x.side;
        let mut out = x.clone();
        for ((ch, w), b) in out.v.chunks_exact_mut(n).zip(&self.w).zip(&self.bias) {
            let mean = ch.iter().sum::<f32>() / n as f32;
            let var = ch.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
            let s = w / (var + 1e-5).sqrt();
            for v in ch {
                *v = ((*v - mean) * s + b).max(0.0);
            }
        }
        out
    }
}

/// Makes the numbers of one place even, then scales them.
#[derive(Debug)]
struct Level {
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Level {
    fn run(&self, x: &mut [f32]) {
        let c = self.w.len();
        for x in x.chunks_exact_mut(c) {
            let mean = x.iter().sum::<f32>() / c as f32;
            let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
            let s = 1.0 / (var + 1e-5).sqrt();
            for (i, (v, w)) in x.iter_mut().zip(&self.w).enumerate() {
                *v = (*v - mean) * s * w + self.bias.get(i).copied().unwrap_or(0.0);
            }
        }
    }
}

#[derive(Debug)]
struct Linear {
    c: [usize; 2],
    /// Turned over: from x to.
    w: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let [from, to] = self.c;
        let n = x.len() / from;
        let mut out = vec![0.0; n * to];
        times(n, from, to, x, &self.w, &mut out);
        for row in out.chunks_exact_mut(to) {
            for (v, b) in row.iter_mut().zip(&self.bias) {
                *v += b;
            }
        }
        out
    }
}

fn gelu(x: &mut [f32]) {
    for v in x {
        let t = (0.797_884_6 * (*v + 0.044_715 * *v * *v * *v)).tanh();
        *v *= 0.5 * (1.0 + t);
    }
}

#[derive(Debug)]
struct Block {
    first: Even,
    skip: Option<Conv>,
    a: Conv,
    second: Even,
    b: Conv,
}

/// One round of thinking over time.
#[derive(Debug)]
struct Mix {
    level: Level,
    /// Four taps of three moments for every channel.
    up: Table,
    up_bias: Vec<f32>,
    again: Table,
    again_bias: Vec<f32>,
    level_2: Level,
    wide: Linear,
    back: Linear,
}

impl Mix {
    /// `x` is one row a picture.
    fn run(&self, x: &mut [f32]) {
        let n = x.len() / WIDE;
        let mut y = x.to_vec();
        self.level.run(&mut y);
        let mut a = vec![0.0; n * WIDE * 4];
        let tap = |v: &[f32], w: usize, t: usize, c: usize, k: usize| {
            let t = (t + k).wrapping_sub(1);
            if t < n { v[t * w + c] } else { 0.0 }
        };
        for t in 0..n {
            for c in 0..WIDE * 4 {
                a[t * WIDE * 4 + c] = self.up_bias[c]
                    + (0..3)
                        .map(|k| self.up.data[c * 3 + k] * tap(&y, WIDE, t, c / 4, k))
                        .sum::<f32>();
            }
        }
        gelu(&mut a);
        for t in 0..n {
            for c in 0..WIDE * 4 {
                x[t * WIDE + c / 4] += self.again_bias[c]
                    + (0..3)
                        .map(|k| self.again.data[c * 3 + k] * tap(&a, WIDE * 4, t, c, k))
                        .sum::<f32>();
            }
        }
        let mut y = x.to_vec();
        self.level_2.run(&mut y);
        let mut y = self.wide.run(&y);
        gelu(&mut y);
        for (x, y) in x.iter_mut().zip(self.back.run(&y)) {
            *x += y;
        }
    }
}

/// What the net sees in one picture.
#[derive(Clone, Debug)]
pub struct Look {
    /// At a quarter of the size, at an eighth, and at a sixteenth.
    fine: [Grid; 3],
    /// Of the small picture, for the first search.
    rough: Grid,
}

/// Where a point is in one picture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Seen {
    /// In pixels of the square picture.
    pub x: f32,
    pub y: f32,
    /// How sure the net is that it sees the point and that it is here, 0 to 1.
    pub sure: f32,
}

/// The tracker.
#[derive(Debug)]
pub struct Net {
    start: Conv,
    blocks: Vec<Block>,
    extra: Vec<(Level, Conv, Conv)>,
    cost: [Conv; 3],
    cost_out: [Linear; 2],
    into: Linear,
    mixes: Vec<Mix>,
    level: Level,
    out: Linear,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl Net {
    /// Builds it from its numbers.
    pub fn new(mut all: Tables) -> Result<Self, String> {
        let mut take = |name: String| {
            all.remove(&name)
                .ok_or(format!("the tracker's file lacks {name}"))
        };
        macro_rules! conv {
            ($name:expr, $step:expr, $pad:expr, $bias:expr) => {{
                let w = take(format!("{}.weight", $name))?;
                let bias = if $bias {
                    take(format!("{}.bias", $name))?.data
                } else {
                    Vec::new()
                };
                Conv::new(w, $step, $pad, bias)
            }};
        }
        macro_rules! linear {
            ($name:expr) => {{
                let w = take(format!("{}.weight", $name))?;
                let [to, from] = [w.shape[0], w.shape[1]];
                let turned = (0..from * to)
                    .map(|i| w.data[i % to * from + i / to])
                    .collect();
                Linear {
                    c: [from, to],
                    w: turned,
                    bias: take(format!("{}.bias", $name))?.data,
                }
            }};
        }
        macro_rules! level {
            ($name:expr, $bias:expr) => {
                Level {
                    w: take(format!("{}.weight", $name))?.data,
                    bias: if $bias {
                        take(format!("{}.bias", $name))?.data
                    } else {
                        Vec::new()
                    },
                }
            };
        }
        macro_rules! even {
            ($name:expr) => {
                Even {
                    w: take(format!("{}.weight", $name))?.data,
                    bias: take(format!("{}.bias", $name))?.data,
                }
            };
        }
        let start = conv!("resnet_torch.initial_conv", 2, 2, false);
        let mut blocks = Vec::new();
        for (g, step) in [1, 2, 2, 1].into_iter().enumerate() {
            for k in 0..2 {
                let n = format!("resnet_torch.block_groups.{g}.blocks.{k}");
                let step = if k == 0 { step } else { 1 };
                blocks.push(Block {
                    first: even!(format!("{n}.bn_0")),
                    skip: if k == 0 {
                        Some(conv!(format!("{n}.proj_conv"), step, 0, false))
                    } else {
                        None
                    },
                    a: conv!(
                        format!("{n}.conv_0"),
                        step,
                        if step == 1 { 1 } else { 0 },
                        false
                    ),
                    second: even!(format!("{n}.bn_1")),
                    b: conv!(format!("{n}.conv_1"), 1, 1, false),
                });
            }
        }
        let mut extra = Vec::new();
        for k in 0..5 {
            let n = format!("extra_convs.blocks.{k}");
            extra.push((
                level!(format!("{n}.layer_norm"), true),
                conv!(format!("{n}.conv"), 1, 1, true),
                conv!(format!("{n}.conv_1"), 1, 1, true),
            ));
        }
        let c = "torch_cost_volume_track_mods";
        let cost = [
            conv!(format!("{c}.hid1"), 1, 1, true),
            conv!(format!("{c}.hid2"), 1, 1, true),
            conv!(format!("{c}.hid3"), 2, 0, true),
        ];
        let cost_out = [
            linear!(format!("{c}.hid4")),
            linear!(format!("{c}.occ_out")),
        ];
        let mut mixes = Vec::new();
        for k in 0..12 {
            let n = format!("torch_pips_mixer.blocks.{k}");
            mixes.push(Mix {
                level: level!(format!("{n}.layer_norm"), false),
                up: take(format!("{n}.mlp1_up.weight"))?,
                up_bias: take(format!("{n}.mlp1_up.bias"))?.data,
                again: take(format!("{n}.mlp1_up_1.weight"))?,
                again_bias: take(format!("{n}.mlp1_up_1.bias"))?.data,
                level_2: level!(format!("{n}.layer_norm_1"), false),
                wide: linear!(format!("{n}.conv_channels_mixer.mlp2_up")),
                back: linear!(format!("{n}.conv_channels_mixer.mlp2_down")),
            });
        }
        Ok(Self {
            start,
            blocks,
            extra,
            cost,
            cost_out,
            into: linear!("torch_pips_mixer.linear"),
            mixes,
            level: level!("torch_pips_mixer.layer_norm", false),
            out: linear!("torch_pips_mixer.linear_1"),
        })
    }

    /// Looks at one picture: `SIDE` x `SIDE` pixels of red, green and blue.
    #[must_use]
    pub fn look(&self, rgb: &[u8]) -> Look {
        assert_eq!(rgb.len(), SIDE * SIDE * 3);
        let big = Map {
            c: 3,
            side: SIDE,
            v: (0..3)
                .flat_map(|c| {
                    rgb.iter()
                        .skip(c)
                        .step_by(3)
                        .map(|v| f32::from(*v) / 127.5 - 1.0)
                })
                .collect(),
        };
        let mut small = Map {
            c: 3,
            side: SMALL,
            v: vec![0.0; 3 * SMALL * SMALL],
        };
        for (i, v) in small.v.iter_mut().enumerate() {
            let at =
                i / (SMALL * SMALL) * SIDE * SIDE + i / SMALL % SMALL * 2 * SIDE + i % SMALL * 2;
            *v = 0.25 * (big.v[at] + big.v[at + 1] + big.v[at + SIDE] + big.v[at + SIDE + 1]);
        }
        let [high, low] = self.sees(&big);
        let [_, rough] = self.sees(&small);
        let half = low.halved();
        Look {
            fine: [high, low, half],
            rough,
        }
    }

    fn sees(&self, x: &Map) -> [Grid; 2] {
        let mut x = self.start.run(x);
        let mut high = None;
        for (k, b) in self.blocks.iter().enumerate() {
            let y = b.first.run(&x);
            if let Some(skip) = &b.skip {
                x = skip.run(&y);
            }
            let y = b.b.run(&b.second.run(&b.a.run(&y)));
            for (x, y) in x.v.iter_mut().zip(y.v) {
                *x += y;
            }
            if k == 3 {
                high = Some(x.last().even());
            }
        }
        for (level, a, b) in &self.extra {
            let mut y = x.last();
            level.run(&mut y.v);
            x = y.first();
            let mut y = a.run(&x);
            gelu(&mut y.v);
            for (x, y) in x.v.iter_mut().zip(b.run(&y).v) {
                *x += y;
            }
        }
        [high.unwrap_or_else(|| x.last()), x.last().even()]
    }

    /// Follows one point, `x` and `y` in pixels of picture `at`, through all
    /// pictures.
    #[must_use]
    pub fn follow(&self, looks: &[Look], at: usize, x: f32, y: f32) -> Vec<Seen> {
        let k = SMALL as f32 / SIDE as f32;
        let (x, y) = (x * k, y * k);
        let here = &looks[at];
        let ask = here.rough.at(x / 8.0, y / 8.0, true);
        let mut seen: Vec<[f32; 4]> = looks.iter().map(|l| self.search(&ask, &l.rough)).collect();
        seen[at][..2].copy_from_slice(&[x, y]);
        let scale = here.fine.each_ref().map(|g| g.side as f32 / SMALL as f32);
        let high = here.fine[0].at(x * scale[0], y * scale[0], true);
        let low = here.fine[1].at(x * scale[1], y * scale[1], true);
        let mut known = [high, low].concat().repeat(looks.len());
        let asks = [0..HIGH, HIGH..HIGH + LOW, HIGH..HIGH + LOW];
        let row = 4 + HIGH + LOW + 3 * 49;
        for _ in 0..ROUNDS {
            let mut input = Vec::with_capacity(row * looks.len());
            for ((look, s), known) in looks.iter().zip(&seen).zip(known.chunks_exact(HIGH + LOW)) {
                input.extend([0.0, 0.0, s[2], s[3]]);
                input.extend_from_slice(known);
                for ((grid, scale), ask) in look.fine.iter().zip(scale).zip(&asks) {
                    for i in 0..49usize {
                        let (dy, dx) = ((i / 7) as f32 - 3.0, (i % 7) as f32 - 3.0);
                        input.push(grid.meets(
                            s[0] * scale + dx,
                            s[1] * scale + dy,
                            &known[ask.clone()],
                        ));
                    }
                }
            }
            let mut x = self.into.run(&input);
            for m in &self.mixes {
                m.run(&mut x);
            }
            self.level.run(&mut x);
            let x = self.out.run(&x);
            for ((x, s), known) in x
                .as_chunks::<{ 4 + HIGH + LOW }>()
                .0
                .iter()
                .zip(&mut seen)
                .zip(known.chunks_exact_mut(HIGH + LOW))
            {
                s[0] += x[0] * k;
                s[1] += x[1] * k;
                s[2] += x[2];
                s[3] += x[3];
                for (k, x) in known.iter_mut().zip(&x[4..]) {
                    *k += x;
                }
            }
        }
        seen.iter()
            .map(|s| Seen {
                x: s[0] / k,
                y: s[1] / k,
                sure: sigmoid(-s[2]) * sigmoid(-s[3]),
            })
            .collect()
    }

    /// Follows many points at once: picture, x and y of each.
    #[must_use]
    pub fn follow_all(&self, looks: &[Look], points: &[(usize, f32, f32)]) -> Vec<Vec<Seen>> {
        points
            .par_iter()
            .map(|&(at, x, y)| self.follow(looks, at, x, y))
            .collect()
    }

    /// The first rough search over the whole small picture: x, y, how far it
    /// thinks the point is hidden, and how far off it thinks it is.
    fn search(&self, ask: &[f32], grid: &Grid) -> [f32; 4] {
        let n = grid.side;
        let fits = grid.v.chunks_exact(grid.c).map(|g| dot(g, ask)).collect();
        let mut a = self.cost[0].run(&Map {
            c: 1,
            side: n,
            v: fits,
        });
        a.v.iter_mut().for_each(|v| *v = v.max(0.0));
        let heat = self.cost[1].run(&a).v;
        let (best, top) =
            heat.iter().enumerate().fold(
                (0, f32::MIN),
                |m, (i, v)| if *v > m.1 { (i, *v) } else { m },
            );
        let (mut sum, mut x, mut y) = (0.0, 0.0, 0.0);
        for (i, v) in heat.iter().enumerate() {
            let (dx, dy) = ((i % n).abs_diff(best % n), (i / n).abs_diff(best / n));
            if dx * dx + dy * dy < 25 {
                let w = ((v - top) * 20.0).exp();
                sum += w;
                x += w * ((i % n) as f32 + 0.5);
                y += w * ((i / n) as f32 + 0.5);
            }
        }
        let mut b = self.cost[2].run(&a);
        b.v.iter_mut().for_each(|v| *v = v.max(0.0));
        let m: Vec<f32> =
            b.v.chunks_exact(b.side * b.side)
                .map(|c| c.iter().sum::<f32>() / c.len() as f32)
                .collect();
        let mut h = self.cost_out[0].run(&m);
        h.iter_mut().for_each(|v| *v = v.max(0.0));
        let h = self.cost_out[1].run(&h);
        let s = SMALL as f32 / n as f32;
        [x / sum * s, y / sum * s, h[0], h[1]]
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (a, ra) = a.as_chunks::<8>();
    let (b, rb) = b.as_chunks::<8>();
    let mut s = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            s[i] += a[i] * b[i];
        }
    }
    s.iter().sum::<f32>() + ra.iter().zip(rb).map(|(a, b)| a * b).sum::<f32>()
}

impl Map {
    fn last(&self) -> Grid {
        let n = self.side * self.side;
        let mut v = vec![0.0; self.v.len()];
        for (c, ch) in self.v.chunks_exact(n).enumerate() {
            for (to, x) in v.iter_mut().skip(c).step_by(self.c).zip(ch) {
                *to = *x;
            }
        }
        Grid {
            c: self.c,
            side: self.side,
            v,
        }
    }
}

impl Grid {
    fn first(&self) -> Map {
        let v = (0..self.c)
            .flat_map(|c| self.v.iter().skip(c).step_by(self.c).copied())
            .collect();
        Map {
            c: self.c,
            side: self.side,
            v,
        }
    }

    /// Every place scaled to length one.
    fn even(mut self) -> Self {
        for p in self.v.chunks_exact_mut(self.c) {
            let s = 1.0 / p.iter().map(|v| v * v).sum::<f32>().max(1e-12).sqrt();
            p.iter_mut().for_each(|v| *v *= s);
        }
        self
    }

    fn halved(&self) -> Self {
        let side = self.side / 2;
        let at = |x: usize, y: usize, c: usize| self.v[(y * self.side + x) * self.c + c];
        let mut v = Vec::with_capacity(side * side * self.c);
        for i in 0..side * side {
            let (x, y) = (i % side * 2, i / side * 2);
            v.extend((0..self.c).map(|c| {
                0.25 * (at(x, y, c) + at(x + 1, y, c) + at(x, y + 1, c) + at(x + 1, y + 1, c))
            }));
        }
        Self { c: self.c, side, v }
    }

    /// The four places around a point, where the first pixel's middle is 0.5,
    /// with their weights. Outside the picture there is nothing.
    fn around(&self, x: f32, y: f32) -> [(Option<&[f32]>, f32); 4] {
        let (x, y) = (x - 0.5, y - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let side = self.side as f32;
        let place = |x: f32, y: f32| {
            ((0.0..side).contains(&x) && (0.0..side).contains(&y))
                .then(|| &self.v[(y as usize * self.side + x as usize) * self.c..][..self.c])
        };
        let (x, y) = (x.floor(), y.floor());
        [
            (place(x, y), (1.0 - fx) * (1.0 - fy)),
            (place(x + 1.0, y), fx * (1.0 - fy)),
            (place(x, y + 1.0), (1.0 - fx) * fy),
            (place(x + 1.0, y + 1.0), fx * fy),
        ]
    }

    /// What is at a point; `held` keeps it inside the picture.
    fn at(&self, x: f32, y: f32, held: bool) -> Vec<f32> {
        let most = self.side as f32 - 0.5;
        let (x, y) = if held {
            (x.clamp(0.5, most), y.clamp(0.5, most))
        } else {
            (x, y)
        };
        let mut out = vec![0.0; self.c];
        for (p, w) in self.around(x, y) {
            for (o, v) in out.iter_mut().zip(p.unwrap_or(&[])) {
                *o += v * w;
            }
        }
        out
    }

    /// How well a point fits what is asked for.
    fn meets(&self, x: f32, y: f32, ask: &[f32]) -> f32 {
        self.around(x, y)
            .iter()
            .map(|(p, w)| p.map_or(0.0, |p| w * dot(p, ask)))
            .sum()
    }
}
