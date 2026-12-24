//! Soft plumage, barb by barb.

use crate::trace::{Rng, Tri};
use crate::{corner, smooth};
use bevy_math::{Vec3, vec2};
use foreplay_fauna::{Feather3, Loft};
use std::f32::consts::PI;

pub const BARB: u16 = 10;

/// A soft feather: every barb a strand of its own, loose at the end, so that
/// one feather melts into the next. `mm` is the size of a hummingbird's
/// millimetre, `many` the barbs on either side, `dye` the colour along it.
pub fn fluff(
    tris: &mut Vec<Tri>,
    f: &Feather3,
    body: &Loft,
    mm: f32,
    many: usize,
    dye: impl Fn(f32, f32) -> Vec3,
    rng: &mut Rng,
) {
    let long = f.vane.long;
    let half = f.vane.half[0];
    let turn = f.aim;
    for side in [1.0f32, -1.0] {
        for i in 0..many {
            let s = 0.22 + 0.76 * (i as f32 + rng.next()) / many as f32;
            let way = vec2(turn.cos(), turn.sin());
            let mut q = f.root + way * (s * long) / body.stretch(f.root.x, f.root.y);
            // Barbs near the tip are short and point nearly along the shaft.
            let reach = (0.20 + 0.16 * (s * PI).sin()) * long * (0.75 + 0.5 * rng.next());
            let open =
                (half / reach * (1.15 - 0.75 * s)).min(1.0).asin() * (0.7 + 0.6 * rng.next());
            let stray = 0.22 * (rng.next() - 0.5);
            let lift = (0.02 + 0.10 * rng.next() * rng.next()) * mm;
            let wide = 0.0125 * mm * (0.8 + 0.5 * rng.next());
            let steps = 5;
            let shade = 0.88 + 0.24 * rng.next();
            let mut line = Vec::with_capacity(steps + 1);
            let mut folded = body.stretch(f.root.x, f.root.y).x < 0.35;
            for k in 0..=steps {
                let t = k as f32 / steps as f32;
                let v = (s + t * reach / long).min(1.15);
                let n = body.out(q.x, q.y);
                let h = f.rise[0] * smooth(0.0, 0.30, v) + f.rise[1] * v + lift * t + 0.02 * mm;
                line.push((body.at(q.x, q.y) + n * h, n, v));
                let a = turn + side * open * (1.0 - 0.65 * t) + stray * t;
                let run = body.stretch(q.x, q.y);
                folded |= run.x < 0.25;
                q += vec2(a.cos(), a.sin()) * (reach / steps as f32) / run;
            }
            if folded {
                continue;
            }
            // Where the skin folds in on itself a strand would fly off.
            let far = 3.0 * reach / steps as f32 + 1.0;
            if line.windows(2).any(|w| w[0].0.distance(w[1].0) > far) {
                continue;
            }
            let colour = |v: f32| dye(v.min(1.0), side) * shade;
            let at = |k: usize, x: f32| {
                let (p, n, v) = line[k];
                let run = line[(k + 1).min(steps)].0 - line[k.saturating_sub(1)].0;
                let across = n.cross(run).normalize_or(Vec3::X);
                let w = wide * (1.0 - 0.8 * k as f32 / steps as f32);
                corner(
                    p + across * w * x,
                    (n + across * x * 0.7).normalize(),
                    colour(v),
                )
            };
            for k in 0..steps {
                for c in [
                    [at(k, -1.0), at(k, 1.0), at(k + 1, -1.0)],
                    [at(k, 1.0), at(k + 1, 1.0), at(k + 1, -1.0)],
                ] {
                    tris.push(Tri { c, kind: BARB });
                }
            }
        }
    }
}
