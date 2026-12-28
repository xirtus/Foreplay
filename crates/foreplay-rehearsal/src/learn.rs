// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Trains [`Instinct`] on the CPU: plain gradient steps (Adam), a few
//! minutes for a few hundred moves.

use bevy_math::Quat;
use foreplay_motion::comfort::Body;
use foreplay_motion::instinct::{IN, Instinct, JOINTS, OUT, TIPS, ask, axes, bend, bring, mirror, twin};
use foreplay_motion::rig_instinct::{RigInstinct, RigSchema};
use foreplay_motion::skeleton::{Clip, Globals, Skeleton};
use rayon::prelude::*;

/// One question with its answer.
pub struct Pair {
    pub x: [f32; IN],
    pub y: [f32; OUT],
}

/// What matters more: a wrong chest moves everything it carries.
fn weight(k: usize) -> f32 {
    match k { 0..=2 => 2.0, 3..=5 => 0.8, 6 | 10 => 1.5, 7 | 11 | 14 | 18 => 1.6, 8 | 12 | 15 | 19 => 1.0, _ => 0.4 }
}

/// Poses of one move and of its mirror image, at most `most` of them.
pub fn pairs(sk: &Skeleton, clip: &Clip, most: usize) -> Vec<Pair> {
    let ids = JOINTS.map(|n| sk.find(&[n]).unwrap());
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let step = clip.len().div_ceil(most).max(1);
    let mut g = Globals::default();
    let mut out = vec![];
    for i in (0..clip.len()).step_by(step) {
        sk.fk(clip.root[i], &clip.rot[i], &mut g);
        let x = ask((g.pos[0], g.rot[0]), tips.map(|t| g.pos[t]));
        let mut y = [0.0; OUT];
        for (k, j) in ids.iter().enumerate() {
            y[k * 6..k * 6 + 6].copy_from_slice(&axes(clip.rot[i][*j]));
        }
        // A mirror flips x: of the two axes, x keeps its x and y its y, z.
        let mut m = [0.0; OUT];
        for k in 0..JOINTS.len() {
            let o = twin(k) * 6;
            for (q, s) in [1.0, -1.0, -1.0, -1.0, 1.0, 1.0].iter().enumerate() {
                m[k * 6 + q] = y[o + q] * s;
            }
        }
        out.push(Pair { x: mirror(&x), y: m });
        out.push(Pair { x, y });
    }
    out
}

/// Keep clip boundaries when concatenating training rows. Mirrors and
/// originals alternate, so a linked predecessor is two slots earlier.
/// Long gaps from subsampling are unsuitable for short-time supervision.
pub fn sequence(sk: &Skeleton, clip: &Clip, most: usize) -> impl Iterator<Item = (Pair, bool)> {
    let dt = clip.len().div_ceil(most).max(1) as f32 / clip.fps;
    pairs(sk, clip, most).into_iter().enumerate().map(move |(i, pair)| {
        (pair, i >= 2 && dt > 0.0 && dt <= 0.1)
    })
}

/// A move as `n` questions spread over it, and the same in a mirror.
pub fn looks(sk: &Skeleton, clip: &Clip, n: usize) -> [Vec<[f32; IN]>; 2] {
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let mut g = Globals::default();
    let v: Vec<_> = (0..n).map(|i| {
        let i = i * (clip.len() - 1) / (n - 1).max(1);
        sk.fk(clip.root[i], &clip.rot[i], &mut g);
        ask((g.pos[0], g.rot[0]), tips.map(|t| g.pos[t]))
    }).collect();
    let m = v.iter().map(mirror).collect();
    [v, m]
}

/// How far apart hands, feet and head are in two questions, in leg lengths.
pub fn apart(a: &[f32; IN], b: &[f32; IN]) -> f32 {
    (0..5).map(|k| (0..3).map(|i| (a[k * 3 + i] - b[k * 3 + i]).powi(2)).sum::<f32>().sqrt()).sum::<f32>() / 5.0
}

struct Dice(u64);
impl Dice {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Learn from `data` for about `seconds`. Prints the error as it goes.
pub fn learn(data: &[Pair], hidden: &[usize], seconds: f32, sources: String) -> Instinct {
    learn_with_progress(data, hidden, seconds, sources, None, |part, loss| {
        eprintln!("  {:.0} %: error {:.4}", part * 100.0, loss);
    })
}

/// Learn from `data` for about `seconds`, reporting `(fraction_0_to_1, recent_loss)`
/// and stopping early if `cancel` is set.
pub fn learn_with_progress(
    data: &[Pair],
    hidden: &[usize],
    seconds: f32,
    sources: String,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    on_progress: impl Fn(f32, f32),
) -> Instinct {
    learn_sequence(data, &[], hidden, seconds, sources, cancel, on_progress)
}

/// Train with the predecessor flags from [`sequence`]. Untagged input keeps
/// the original independent pose objective.
pub fn learn_sequence(
    data: &[Pair],
    linked: &[bool],
    hidden: &[usize],
    seconds: f32,
    sources: String,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    on_progress: impl Fn(f32, f32),
) -> Instinct {
    assert!(linked.is_empty() || linked.len() == data.len());
    let mut d = Dice(0x9E37_79B9_7F4A_7C15);
    let n = data.len() as f32;
    let (mut mean, mut scale) = ([0.0f32; IN], [0.0f32; IN]);
    for p in data { for i in 0..IN { mean[i] += p.x[i] / n } }
    for p in data { for i in 0..IN { scale[i] += (p.x[i] - mean[i]).powi(2) / n } }
    for s in &mut scale { *s = 1.0 / s.sqrt().max(0.05) }
    let sizes: Vec<usize> = [IN].iter().chain(hidden).chain(&[OUT]).copied().collect();
    let mut layers: Vec<(Vec<f32>, Vec<f32>)> = sizes.windows(2).map(|s| {
        let k = (3.0 / s[0] as f32).sqrt();
        ((0..s[0] * s[1]).map(|_| (d.next() * 2.0 - 1.0) * k).collect(), vec![0.0; s[1]])
    }).collect();
    // Start from the average pose.
    let end = layers.len() - 1;
    layers[end].0.iter_mut().for_each(|w| *w *= 0.1);
    for p in data { for i in 0..OUT { layers[end].1[i] += p.y[i] / n } }
    let mut net = Instinct { mean, scale, sizes, layers, sources };
    if data.is_empty() { return net }
    let zero = |net: &Instinct| net.layers.iter().map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()])).collect::<Vec<_>>();
    let (mut m1, mut m2) = (zero(&net), zero(&net));
    const BATCH: usize = 256;
    let began = std::time::Instant::now();
    let (mut step, mut sum, mut told) = (0i32, 0.0f32, 0.0f32);
    loop {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        let part = began.elapsed().as_secs_f32() / seconds.max(0.01);
        if part >= 1.0 { break }
        let pick: Vec<usize> = (0..BATCH).map(|_| (d.next() * n) as usize % data.len()).collect();
        let (g, loss) = pick.par_chunks(BATCH / 8).map(|c| {
            let mut g = zero(&net);
            let l: f32 = c.iter().enumerate().map(|(slot, &i)| {
                sample(&net, data, linked, i, slot, &mut g)
            }).sum();
            (g, l)
        }).reduce(|| (zero(&net), 0.0), |mut a, b| {
            for (x, y) in a.0.iter_mut().zip(&b.0) {
                x.0.iter_mut().zip(&y.0).for_each(|(p, q)| *p += q);
                x.1.iter_mut().zip(&y.1).for_each(|(p, q)| *p += q);
            }
            (a.0, a.1 + b.1)
        });
        step += 1;
        sum += loss / BATCH as f32;
        // Big steps first, then smaller and smaller.
        let rate = 2e-3 * (0.5 + 0.5 * (part * std::f32::consts::PI).cos()) + 1e-5;
        let (c1, c2) = (1.0 - 0.9f32.powi(step), 1.0 - 0.999f32.powi(step));
        let upd = |w: &mut [f32], g: &[f32], a: &mut [f32], b: &mut [f32], keep: f32| {
            for i in 0..w.len() {
                let g = g[i] / BATCH as f32;
                a[i] = 0.9 * a[i] + 0.1 * g;
                b[i] = 0.999 * b[i] + 0.001 * g * g;
                w[i] -= rate * (a[i] / c1 / ((b[i] / c2).sqrt() + 1e-8) + keep * w[i]);
            }
        };
        for l in 0..net.layers.len() {
            upd(&mut net.layers[l].0, &g[l].0, &mut m1[l].0, &mut m2[l].0, 1e-3);
            upd(&mut net.layers[l].1, &g[l].1, &mut m1[l].1, &mut m2[l].1, 0.0);
        }
        if step % 100 == 0 {
            let avg = sum / 100.0;
            if part > told + 0.05 {
                on_progress(part.clamp(0.0, 1.0), avg);
                told = part;
            }
            sum = 0.0;
        }
    }
    on_progress(1.0, sum / (step % 100).max(1) as f32);
    net
}

struct Pass {
    v: Vec<Vec<f32>>,
    slope: Vec<Vec<f32>>,
}

fn forward(net: &Instinct, p: &Pair) -> Pass {
    let mut v: Vec<Vec<f32>> = vec![(0..IN).map(|i| (p.x[i] - net.mean[i]) * net.scale[i]).collect()];
    let mut slope: Vec<Vec<f32>> = vec![];
    let last = net.layers.len() - 1;
    for (l, (w, b)) in net.layers.iter().enumerate() {
        let x = &v[l];
        let (mut o, mut s) = (Vec::with_capacity(b.len()), Vec::with_capacity(b.len()));
        for (row, b) in w.chunks_exact(x.len()).zip(b) {
            let z = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + b;
            let (y, d) = if l == last { (z, 1.0) } else { bend(z) };
            o.push(y);
            s.push(d);
        }
        v.push(o);
        slope.push(s);
    }
    Pass { v, slope }
}

fn accumulate(net: &Instinct, pass: Pass, mut e: Vec<f32>, g: &mut [(Vec<f32>, Vec<f32>)]) {
    let Pass { v, slope } = pass;
    let last = net.layers.len() - 1;
    for l in (0..=last).rev() {
        let x = &v[l];
        let (w, _) = &net.layers[l];
        let mut next = vec![0.0; x.len()];
        for (r, s) in slope[l].iter().enumerate() {
            let d = e[r] * s;
            g[l].1[r] += d;
            let row = &w[r * x.len()..(r + 1) * x.len()];
            let grow = &mut g[l].0[r * x.len()..(r + 1) * x.len()];
            for i in 0..x.len() {
                grow[i] += d * x[i];
                next[i] += d * row[i];
            }
        }
        e = next;
    }
}

// Spend one extra forward/backward pass per four samples at most. Match
// the recorded change in joint axes, so a fast nod has a fast target too.
pub(crate) fn sample(
    net: &Instinct, data: &[Pair], linked: &[bool], i: usize, slot: usize,
    g: &mut [(Vec<f32>, Vec<f32>)],
) -> f32 {
    let previous = (slot % 4 == 0 && i >= 2 && linked.get(i) == Some(&true)).then(|| &data[i - 2]);
    back(net, &data[i], previous, g)
}

fn back(net: &Instinct, p: &Pair, previous: Option<&Pair>, g: &mut [(Vec<f32>, Vec<f32>)]) -> f32 {
    let current = forward(net, p);
    let residual = |pass: &Pass, row: &Pair, i: usize| pass.v[net.layers.len()][i] - row.y[i];
    let mut loss = 0.0;
    let mut grad = vec![0.0; OUT];
    for (i, d) in grad.iter_mut().enumerate() {
        let w = weight(i / 6) / OUT as f32;
        let r = residual(&current, p, i);
        loss += w * r * r;
        *d = 2.0 * w * r;
    }
    if let Some(prev) = previous {
        let before = forward(net, prev);
        let mut other = vec![0.0; OUT];
        for i in 0..OUT {
            let w = 0.5 * weight(i / 6) / OUT as f32;
            let delta = residual(&current, p, i) - residual(&before, prev, i);
            loss += w * delta * delta;
            other[i] = -2.0 * w * delta;
            grad[i] -= other[i];
        }
        accumulate(net, before, other, g);
    }
    accumulate(net, current, grad, g);
    loss
}

/// Mean distance (cm) of elbows, knees, and chest and collar bones from where
/// a move really had them, given only its hips, hands, feet and head:
/// `[without instinct, with it]`.
pub fn exam(net: &Instinct, sk: &Skeleton, body: &Body, clips: &[&Clip]) -> [[f32; 3]; 2] {
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let ask_for = [["LeftForeArm", "RightForeArm"], ["LeftShin", "RightShin"], ["LeftArm", "RightArm"]].map(|g| g.map(|n| sk.find(&[n]).unwrap()));
    let sums: Vec<([[f32; 3]; 2], usize)> = clips.par_iter().map(|c| {
        let mut e = [[0.0; 3]; 2];
        let mut n = 0;
        let (mut real, mut got) = (Globals::default(), Globals::default());
        // The plain way: stand easily, then bring hands and feet there.
        let mut easy = vec![Quat::IDENTITY; sk.len()];
        for (s, x) in [("Left", 1.0f32), ("Right", -1.0)] {
            easy[sk.find(&[&format!("{s}Arm")]).unwrap()] = Quat::from_rotation_z(-1.2 * x);
            easy[sk.find(&[&format!("{s}ForeArm")]).unwrap()] = Quat::from_rotation_y(-0.5 * x);
            easy[sk.find(&[&format!("{s}Leg")]).unwrap()] = Quat::from_rotation_x(-0.15);
            easy[sk.find(&[&format!("{s}Shin")]).unwrap()] = Quat::from_rotation_x(0.3);
        }
        for i in (0..c.len()).step_by(c.len().div_ceil(30)) {
            sk.fk(c.root[i], &c.rot[i], &mut real);
            let (hips, want) = ((real.pos[0], real.rot[0]), tips.map(|t| real.pos[t]));
            for k in 0..2 {
                if k == 0 {
                    easy[0] = hips.1;
                    sk.fk(hips.0, &easy, &mut got);
                    bring(sk, body, want, &mut got);
                } else {
                    net.fill(sk, body, hips, want, &mut got);
                }
                for (q, js) in ask_for.iter().enumerate() {
                    e[k][q] += js.iter().map(|j| got.pos[*j].distance(real.pos[*j])).sum::<f32>() * 50.0;
                }
            }
            n += 1;
        }
        (e, n)
    }).collect();
    let n: usize = sums.iter().map(|s| s.1).sum();
    let mut e = [[0.0; 3]; 2];
    for s in &sums { for k in 0..2 { for q in 0..3 { e[k][q] += s.0[k][q] / n.max(1) as f32 } } }
    e
}

/// Mean local joint angle error (degrees) over the 22 predicted `JOINTS`
/// on `clips`, comparing [`Instinct::pose`] directly against ground truth.
pub fn exam_deg(net: &Instinct, sk: &Skeleton, clips: &[&Clip]) -> f32 {
    if clips.is_empty() {
        return 0.0;
    }
    let tips = TIPS.map(|n| sk.find(&[n]).unwrap());
    let ids = JOINTS.map(|n| sk.find(&[n]).unwrap());
    let sums: Vec<(f32, usize)> = clips.par_iter().map(|c| {
        let mut real = Globals::default();
        let mut pred = vec![Quat::IDENTITY; sk.len()];
        let mut err = 0.0f32;
        let mut count = 0usize;
        for i in (0..c.len()).step_by(c.len().div_ceil(30).max(1)) {
            sk.fk(c.root[i], &c.rot[i], &mut real);
            let hips = (real.pos[0], real.rot[0]);
            let want = tips.map(|t| real.pos[t]);
            net.pose(sk, hips, want, &mut pred);
            for &j in &ids {
                err += pred[j].angle_between(c.rot[i][j]).to_degrees();
                count += 1;
            }
        }
        (err, count)
    }).collect();
    let total_err: f32 = sums.iter().map(|s| s.0).sum();
    let total_n: usize = sums.iter().map(|s| s.1).sum();
    if total_n == 0 { 0.0 } else { total_err / total_n as f32 }
}

/// One arbitrary-rig question/answer training example with per-channel presence mask.
pub struct RigPair {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub mask: Vec<bool>,
}

/// Train a generalized [`RigInstinct`] (`FPINST02`) for `schema` for about `seconds`.
pub fn learn_rig(
    schema: RigSchema,
    data: &[RigPair],
    hidden: &[usize],
    seconds: f32,
    sources: String,
) -> RigInstinct {
    learn_rig_with_progress(schema, data, hidden, seconds, sources, None, |part, loss| {
        eprintln!("  {:.0} %: error {:.4}", part * 100.0, loss);
    })
}

/// Train a generalized [`RigInstinct`] with progress reporting and cancellation.
pub fn learn_rig_with_progress(
    schema: RigSchema,
    data: &[RigPair],
    hidden: &[usize],
    seconds: f32,
    sources: String,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    on_progress: impl Fn(f32, f32),
) -> RigInstinct {
    let in_dim = schema.input_dim();
    let out_dim = schema.output_dim();
    let offsets = schema.channel_offsets();
    let mut d = Dice(0xA5A5_5A5A_1234_5678);
    let n = data.len().max(1) as f32;
    let mut mean = vec![0.0f32; in_dim];
    let mut scale = vec![0.0f32; in_dim];
    if !data.is_empty() {
        for p in data {
            for i in 0..in_dim {
                mean[i] += p.x[i] / n;
            }
        }
        for p in data {
            for i in 0..in_dim {
                scale[i] += (p.x[i] - mean[i]).powi(2) / n;
            }
        }
        for s in &mut scale {
            *s = 1.0 / s.sqrt().max(0.05);
        }
    } else {
        scale.fill(1.0);
    }

    let sizes: Vec<usize> = [in_dim]
        .iter()
        .chain(hidden)
        .chain(&[out_dim])
        .copied()
        .collect();
    let mut layers: Vec<(Vec<f32>, Vec<f32>)> = sizes
        .windows(2)
        .map(|s| {
            let k = (3.0 / s[0].max(1) as f32).sqrt();
            (
                (0..s[0] * s[1]).map(|_| (d.next() * 2.0 - 1.0) * k).collect(),
                vec![0.0; s[1]],
            )
        })
        .collect();

    // Initialize output bias from masked channel means so absent channels never skew rest poses.
    let end = layers.len() - 1;
    layers[end].0.iter_mut().for_each(|w| *w *= 0.1);
    let mut sum_y = vec![0.0f32; out_dim];
    let mut cnt_y = vec![0usize; out_dim];
    for p in data {
        for (ci, ch) in schema.channels.iter().enumerate() {
            if !p.mask.get(ci).copied().unwrap_or(false) {
                continue;
            }
            let off = offsets[ci];
            let w = ch.output_width();
            for k in 0..w {
                sum_y[off + k] += p.y[off + k];
                cnt_y[off + k] += 1;
            }
        }
    }
    for i in 0..out_dim {
        if cnt_y[i] > 0 {
            layers[end].1[i] = sum_y[i] / cnt_y[i] as f32;
        }
    }

    let mut net = RigInstinct {
        schema,
        mean,
        scale,
        sizes,
        layers,
        sources,
    };
    if data.is_empty() {
        return net;
    }

    let zero = |net: &RigInstinct| {
        net.layers
            .iter()
            .map(|l| (vec![0.0f32; l.0.len()], vec![0.0f32; l.1.len()]))
            .collect::<Vec<_>>()
    };
    let (mut m1, mut m2) = (zero(&net), zero(&net));
    let batch_size: usize = data.len().min(256).max(1);
    let chunk_size: usize = (batch_size / 8).max(1);
    let began = std::time::Instant::now();
    let (mut step, mut sum, mut told) = (0i32, 0.0f32, 0.0f32);
    loop {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            break;
        }
        let part = began.elapsed().as_secs_f32() / seconds.max(0.01);
        if step > 0 && part >= 1.0 {
            break;
        }
        let pick: Vec<usize> = (0..batch_size)
            .map(|_| (d.next() * n) as usize % data.len())
            .collect();
        let (g, loss) = pick
            .par_chunks(chunk_size)
            .map(|c| {
                let mut g = zero(&net);
                let l: f32 = c
                    .iter()
                    .map(|i| back_rig(&net, &offsets, &data[*i], &mut g))
                    .sum();
                (g, l)
            })
            .reduce(
                || (zero(&net), 0.0),
                |mut a, b| {
                    for (x, y) in a.0.iter_mut().zip(&b.0) {
                        x.0.iter_mut().zip(&y.0).for_each(|(p, q)| *p += q);
                        x.1.iter_mut().zip(&y.1).for_each(|(p, q)| *p += q);
                    }
                    (a.0, a.1 + b.1)
                },
            );
        step += 1;
        sum += loss / batch_size as f32;
        let rate = 2e-3 * (0.5 + 0.5 * (part.min(1.0) * std::f32::consts::PI).cos()) + 1e-5;
        let (c1, c2) = (1.0 - 0.9f32.powi(step), 1.0 - 0.999f32.powi(step));
        let denom = batch_size as f32;
        let upd = |w: &mut [f32], g: &[f32], a: &mut [f32], b: &mut [f32], keep: f32| {
            for i in 0..w.len() {
                let gi = g[i] / denom;
                a[i] = 0.9 * a[i] + 0.1 * gi;
                b[i] = 0.999 * b[i] + 0.001 * gi * gi;
                w[i] -= rate * (a[i] / c1 / ((b[i] / c2).sqrt() + 1e-8) + keep * w[i]);
            }
        };
        for l in 0..net.layers.len() {
            upd(&mut net.layers[l].0, &g[l].0, &mut m1[l].0, &mut m2[l].0, 1e-3);
            upd(&mut net.layers[l].1, &g[l].1, &mut m1[l].1, &mut m2[l].1, 0.0);
        }
        if step % 100 == 0 {
            let avg = sum / 100.0;
            if part > told + 0.05 {
                on_progress(part.clamp(0.0, 1.0), avg);
                told = part;
            }
            sum = 0.0;
        }
    }
    on_progress(1.0, sum / (step % 100).max(1) as f32);
    net
}

fn back_rig(
    net: &RigInstinct,
    offsets: &[usize],
    p: &RigPair,
    g: &mut [(Vec<f32>, Vec<f32>)],
) -> f32 {
    let in_dim = net.mean.len();
    let out_dim = net.schema.output_dim();
    let mut v: Vec<Vec<f32>> = vec![
        (0..in_dim)
            .map(|i| (p.x[i] - net.mean[i]) * net.scale[i])
            .collect(),
    ];
    let mut slope: Vec<Vec<f32>> = Vec::with_capacity(net.layers.len());
    let last = net.layers.len() - 1;
    for (l, (w, b)) in net.layers.iter().enumerate() {
        let x = &v[l];
        let (mut o, mut s) = (Vec::with_capacity(b.len()), Vec::with_capacity(b.len()));
        for (row, bias) in w.chunks_exact(x.len()).zip(b) {
            let z = row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>() + bias;
            let (y, d) = if l == last { (z, 1.0) } else { bend(z) };
            o.push(y);
            s.push(d);
        }
        v.push(o);
        slope.push(s);
    }

    let mut active_dims = 0usize;
    for (ci, ch) in net.schema.channels.iter().enumerate() {
        if p.mask.get(ci).copied().unwrap_or(false) {
            active_dims += ch.output_width();
        }
    }
    if active_dims == 0 {
        return 0.0;
    }
    let inv_n = 1.0 / active_dims as f32;
    let mut e = vec![0.0f32; out_dim];
    let mut loss = 0.0f32;
    for (ci, ch) in net.schema.channels.iter().enumerate() {
        if !p.mask.get(ci).copied().unwrap_or(false) {
            continue;
        }
        let off = offsets[ci];
        let width = ch.output_width();
        for k in 0..width {
            let i = off + k;
            let diff = v[last + 1][i] - p.y[i];
            let w = if k < 6 { 1.0 } else { 1.5 };
            loss += w * diff * diff * inv_n;
            e[i] = 2.0 * w * diff * inv_n;
        }
    }

    for l in (0..=last).rev() {
        let x = &v[l];
        let (w, _) = &net.layers[l];
        let mut next = vec![0.0f32; x.len()];
        for (r, s) in slope[l].iter().enumerate() {
            let d = e[r] * s;
            if d == 0.0 {
                continue;
            }
            g[l].1[r] += d;
            let row = &w[r * x.len()..(r + 1) * x.len()];
            let grow = &mut g[l].0[r * x.len()..(r + 1) * x.len()];
            for i in 0..x.len() {
                grow[i] += d * x[i];
                next[i] += d * row[i];
            }
        }
        e = next;
    }
    loss
}

/// Mean local rotation error (degrees) of `net` across all present channels in `data`.
pub fn exam_rig_deg(net: &RigInstinct, data: &[RigPair]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let offsets = net.schema.channel_offsets();
    let (err_sum, count): (f32, usize) = data
        .par_iter()
        .map(|p| {
            let pred = net.answer(&p.x);
            let mut e = 0.0f32;
            let mut c = 0usize;
            for (ci, _) in net.schema.channels.iter().enumerate() {
                if !p.mask.get(ci).copied().unwrap_or(false) {
                    continue;
                }
                let off = offsets[ci];
                let q_pred = foreplay_motion::instinct::turn(&pred[off..off + 6]);
                let q_real = foreplay_motion::instinct::turn(&p.y[off..off + 6]);
                e += q_pred.angle_between(q_real).to_degrees();
                c += 1;
            }
            (e, c)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if count == 0 { 0.0 } else { err_sum / count as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_motion::own;

    /// Learned from our own walks, it bends elbows better than a plain reach
    /// does on a run it never saw.
    #[test]
    fn it_learns_and_carries_over() {
        let sk = own::skeleton();
        let body = Body::human(&sk);
        let style = own::Style::default();
        let data: Vec<Pair> = [own::walk(&style), own::walk(&own::Style::confident()), own::run(&style, 2.8), own::run(&style, 4.5)].iter().flat_map(|c| pairs(&sk, c, 200)).collect();
        let net = learn(&data, &[48], 4.0, "own".into());
        let e = exam(&net, &sk, &body, &[&own::run(&style, 3.6)]);
        assert!(e[1][0] < 4.0 && e[1][0] < 0.7 * e[0][0], "{e:?}");
        assert_eq!(Instinct::from_bytes(&net.to_bytes()), Some(net));
    }

    #[test]
    fn temporal_links_stay_in_take_and_on_the_same_side() {
        let sk = own::skeleton();
        let clip = own::walk(&own::Style::default());
        let (data, links): (Vec<_>, Vec<_>) = (0..2).into_par_iter()
            .flat_map_iter(|_| sequence(&sk, &clip, clip.len())).unzip();
        for i in 0..data.len() {
            assert_eq!(links[i], i % (2 * clip.len()) >= 2);
            if i % 2 == 1 { assert_eq!(data[i - 1].x, mirror(&data[i].x)); }
        }
        assert!(sequence(&sk, &clip, 2).all(|(_, link)| !link));
    }

    /// The slopes it learns by are the real ones.
    #[test]
    fn slopes_match_small_steps() {
        let sk = own::skeleton();
        let data = pairs(&sk, &own::walk(&own::Style::default()), 10);
        let mut net = learn(&data, &[6], 0.05, String::new());
        let mut g: Vec<_> = net.layers.iter().map(|l| (vec![0.0; l.0.len()], vec![0.0; l.1.len()])).collect();
        back(&net, &data[3], Some(&data[1]), &mut g);
        let mut dump = g.clone();
        for (l, i) in [(0, 5), (0, 40), (1, 17)] {
            let old = net.layers[l].0[i];
            let mut at = |x: f32| { net.layers[l].0[i] = x; back(&net, &data[3], Some(&data[1]), &mut dump) };
            let slope = (at(old + 0.02) - at(old - 0.02)) / 0.04;
            at(old);
            assert!((slope - g[l].0[i]).abs() < 2e-3 + 0.05 * slope.abs(), "{slope} {}", g[l].0[i]);
        }
    }
}
