// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! From marks in a few pictures to a point in every picture, with its error.
//!
//! Every mark is followed both ways to the next one. A follower that comes out
//! at the next mark has proved itself; how far off it is says how much to
//! believe it on the way. So the error is measured on this very film, not
//! assumed.

use crate::film::{Film, Square};
use crate::marks::Marks;
use crate::tapir::{Look, Net, SIDE, Seen};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// How well a person hits a point, in pixels of the square picture.
const HAND: f32 = 3.0;

/// Where a point is in one picture, in pixels of the film.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Place {
    pub at: [f32; 2],
    /// Its error, one standard deviation.
    pub off: f32,
    /// A person put it there.
    pub marked: bool,
}

/// Every point (outer) in every picture (inner). `None`: not measured.
pub type Tracks = Vec<Vec<Option<Place>>>;

/// Every picture's square and what the net sees in it, kept from one round of
/// marking to the next: the slow part is done once.
#[derive(Debug, Default)]
pub struct Looks {
    from: usize,
    pub squares: Vec<Square>,
    looks: Vec<Look>,
}

impl Looks {
    /// Looks at all pictures of the marked stretch it has not seen yet, or has
    /// not seen well enough.
    pub fn at(
        &mut self,
        net: &Net,
        film: &Film,
        marks: &Marks,
        tell: &dyn Fn(usize, usize),
    ) -> Result<(), String> {
        let wish = marks.squares()?;
        let mut old: Vec<Option<(Square, Look)>> = (0..wish.len()).map(|_| None).collect();
        for (k, had) in self.squares.drain(..).zip(self.looks.drain(..)).enumerate() {
            if let Some(slot) = (self.from + k)
                .checked_sub(marks.from)
                .and_then(|n| old.get_mut(n))
            {
                *slot = Some(had);
            }
        }
        self.from = marks.from;
        for (o, w) in old.iter_mut().zip(&wish) {
            if o.as_ref().is_some_and(|(s, _)| !s.serves(*w)) {
                *o = None;
            }
        }
        let all = old.iter().filter(|o| o.is_none()).count();
        let mut done = 0;
        let some = rayon::current_num_threads();
        let mut waiting: Vec<(usize, Vec<u8>)> = Vec::new();
        // Run by run of pictures that are missing.
        let mut n = 0;
        while n < wish.len() {
            let from = n;
            while n < wish.len() && old[n].is_none() && n - from < some {
                n += 1;
            }
            if n == from {
                n += 1;
                continue;
            }
            film.each(marks.from + from, marks.from + n - 1, |f, p| {
                waiting.push((f - marks.from, p.cut(wish[f - marks.from], SIDE)))
            })?;
            for (k, l) in waiting
                .par_drain(..)
                .map(|(k, p)| (k, net.look(&p)))
                .collect::<Vec<_>>()
            {
                old[k] = Some((wish[k], l));
                done += 1;
            }
            tell(done, all);
        }
        (self.squares, self.looks) = old.into_iter().flatten().unzip();
        Ok(())
    }

    /// Follows all marked points.
    #[must_use]
    pub fn follow(&self, net: &Net, marks: &Marks) -> Tracks {
        follow(net, &self.looks, marks, &self.squares)
    }
}

/// One follower of a mark: from which picture, and how far beside the mark it
/// was set.
struct Follower {
    spot: usize,
    /// Which of the point's marks it starts from.
    mark: usize,
    first: usize,
    seen: Vec<Seen>,
}

fn follow(net: &Net, looks: &[Look], marks: &Marks, squares: &[Square]) -> Tracks {
    let spots = marks.kind.spots();
    let n = squares.len();
    // In pixels of the squares, pictures counted from the first.
    let known: Vec<Vec<(usize, [f32; 2])>> = (0..spots.len())
        .map(|s| {
            marks
                .of(s)
                .into_iter()
                .map(|(f, p)| (f - marks.from, squares[f - marks.from].inside(p)))
                .collect()
        })
        .collect();
    let mut asks = Vec::new();
    for (s, spot) in spots.iter().enumerate() {
        for (k, &(f, p)) in known[s].iter().enumerate() {
            let first = if k == 0 { 0 } else { known[s][k - 1].0 };
            let last = known[s].get(k + 1).map_or(n - 1, |m| m.0);
            // Beside the mark too: some of them a bit in towards the body, as
            // a mark on a wingtip often lies on what is behind it.
            let inward = spot
                .on
                .and_then(|o| known[o].iter().find(|m| m.0 == f))
                .map(|m| {
                    let d = [m.1[0] - p[0], m.1[1] - p[1]];
                    let l = d[0].hypot(d[1]).max(1.0);
                    [d[0] / l, d[1] / l]
                });
            let mut beside = vec![[0.0, 0.0]];
            if let Some([x, y]) = inward {
                beside.extend([[5.0 * x, 5.0 * y], [10.0 * x, 10.0 * y]]);
                beside.extend([
                    [6.0 * x - 4.0 * y, 6.0 * y + 4.0 * x],
                    [6.0 * x + 4.0 * y, 6.0 * y - 4.0 * x],
                ]);
            } else {
                beside.extend([[4.0, 0.0], [-4.0, 0.0], [0.0, 4.0], [0.0, -4.0]]);
            }
            for b in beside {
                asks.push((s, k, first, last, f, [p[0] + b[0], p[1] + b[1]], b));
            }
        }
    }
    let followers: Vec<Follower> = asks
        .par_iter()
        .map(|&(spot, mark, first, last, f, p, b)| {
            let mut seen = net.follow(&looks[first..=last], f - first, p[0], p[1]);
            for s in &mut seen {
                s.x -= b[0];
                s.y -= b[1];
            }
            Follower {
                spot,
                mark,
                first,
                seen,
            }
        })
        .collect();
    (0..spots.len())
        .map(|s| {
            let mine: Vec<&Follower> = followers.iter().filter(|f| f.spot == s).collect();
            (0..n)
                .map(|t| {
                    let p = join(&known[s], &mine, t)?;
                    let k = squares[t].side / SIDE as f32;
                    Some(Place {
                        at: squares[t].outside(p.at),
                        off: p.off * k,
                        marked: p.marked,
                    })
                })
                .collect()
        })
        .collect()
}

/// Joins what the followers say about picture `t`.
fn join(known: &[(usize, [f32; 2])], all: &[&Follower], t: usize) -> Option<Place> {
    let after = known.partition_point(|m| m.0 < t);
    if let Some(m) = known.get(after).filter(|m| m.0 == t) {
        return Some(Place {
            at: m.1,
            off: HAND,
            marked: true,
        });
    }
    let before = after.checked_sub(1).map(|k| (k, known[k]));
    let next = known.get(after).map(|m| (after, *m));
    // Where each says the point is, its error, and how much it counts.
    let mut said: Vec<([f32; 2], f32)> = Vec::new();
    for (start, end) in [(before, next), (next, before)] {
        let Some((k, (from, _))) = start else {
            continue;
        };
        for f in all.iter().filter(|f| f.mark == k) {
            let s = f.seen[t - f.first];
            let mut at = [s.x, s.y];
            let gone = t.abs_diff(from) as f32;
            let off = if let Some((_, (to, mark))) = end {
                let e = f.seen[to - f.first];
                let miss = [e.x - mark[0], e.y - mark[1]];
                let part = gone / to.abs_diff(from) as f32;
                at = [at[0] - miss[0] * part, at[1] - miss[1] * part];
                // It is right at both ends now. In between it may be off by
                // as much as had to be put right.
                let miss = miss[0].hypot(miss[1]);
                HAND.hypot(miss * 2.0 * (part * (1.0 - part)).sqrt()) + 12.0 * (1.0 - s.sure) * part
            } else {
                // Nothing proves it, so its own doubt has to do.
                HAND.hypot(0.15 * gone) + 40.0 * (1.0 - s.sure)
            };
            said.push((at, off));
        }
    }
    let best = said.iter().map(|s| s.1).fold(f32::MAX, f32::min);
    if best > 32.0 {
        return None;
    }
    // Followers as good as the best say it together. Where they disagree, that
    // is error too.
    said.retain(|s| s.1 < 2.0 * best);
    let weight: f32 = said.iter().map(|s| 1.0 / (s.1 * s.1)).sum();
    let mean = |k: usize| said.iter().map(|s| s.0[k] / (s.1 * s.1)).sum::<f32>() / weight;
    let at = [mean(0), mean(1)];
    let apart = said
        .iter()
        .map(|s| ((s.0[0] - at[0]).powi(2) + (s.0[1] - at[1]).powi(2)) / (s.1 * s.1))
        .sum::<f32>()
        / weight;
    Some(Place {
        at,
        off: best.hypot((0.5 * apart).sqrt()),
        marked: false,
    })
}
