// SPDX-License-Identifier: MPL-2.0
//! Straight-wall grammar in metres. Original solver inspired by the split
//! between per-level corner budgets, facade module repetition and separate
//! style thresholds documented in docs/ports/city-sample/property-index.json.
//! No UE rule strings, asset identifiers or source dimensions are required.
//!
//! Reserve a corner at each end and expand only whole modules. At equal
//! coverage prefer less stretching, then the seeded weighted branch order.
//! Bounded search returns an error on exhaustion rather than treating a
//! truncated search as an optimum. Authoring thresholds for style selection
//! are independent of the shortest achievable layout.

use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub enum Rule {
    /// Extra width is optional and bounded by `stretch`. Use zero for a rigid bay.
    Module {
        id: u16,
        width: f32,
        stretch: f32,
    },
    Sequence(Vec<Rule>),
    /// Positive integer weights. Each repetition gets a fresh deterministic draw.
    Choose(Vec<(u32, Rule)>),
    /// Inclusive limits. Use min=0 for optional groups and min=1 for one-or-more.
    Repeat {
        rule: Box<Rule>,
        min: u16,
        max: u16,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bay {
    pub id: u16,
    /// Centre measured from the left end of the wall, including its corner.
    pub offset: f32,
    pub width: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub bays: Vec<Bay>,
    /// Total width of the two unfilled strips, excluding reserved corners.
    pub residual: f32,
    /// False when the wall still needs a gap treatment.
    pub complete: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrammarError {
    InvalidDimension,
    InvalidRule,
    TooNarrow,
    SearchLimit,
}

const MAX_BAYS: usize = 1024;
const MAX_DEPTH: usize = 32;
const MAX_STATES: usize = 2048;
const MAX_WORK: usize = 4_000_000;

fn dimension(x: f32) -> Result<f64, GrammarError> {
    if x.is_finite() && x >= 0. {
        Ok(x as f64)
    } else {
        Err(GrammarError::InvalidDimension)
    }
}

fn gap(width: f32, corner: f32) -> Result<f64, GrammarError> {
    let free = dimension(width)? - 2. * dimension(corner)?;
    if width == 0. {
        Err(GrammarError::InvalidDimension)
    } else if free < 0. {
        Err(GrammarError::TooNarrow)
    } else {
        Ok(free)
    }
}

fn inspect(rule: &Rule, depth: usize, nodes: &mut usize) -> Result<f64, GrammarError> {
    *nodes += 1;
    if depth > MAX_DEPTH || *nodes > MAX_STATES {
        return Err(GrammarError::SearchLimit);
    }
    match rule {
        Rule::Module { width, stretch, .. } => {
            dimension(*stretch)?;
            if *width == 0. {
                return Err(GrammarError::InvalidDimension);
            }
            dimension(*width)
        }
        Rule::Sequence(items) => {
            if items.is_empty() {
                return Err(GrammarError::InvalidRule);
            }
            items
                .iter()
                .try_fold(0., |sum, r| Ok(sum + inspect(r, depth + 1, nodes)?))
        }
        Rule::Choose(items) => {
            if items.is_empty() {
                return Err(GrammarError::InvalidRule);
            }
            let mut best = f64::INFINITY;
            for (weight, r) in items {
                if *weight == 0 {
                    return Err(GrammarError::InvalidRule);
                }
                best = best.min(inspect(r, depth + 1, nodes)?);
            }
            Ok(best)
        }
        Rule::Repeat { rule, min, max } => {
            if min > max {
                return Err(GrammarError::InvalidRule);
            }
            if usize::from(*max) > MAX_BAYS {
                return Err(GrammarError::SearchLimit);
            }
            Ok(inspect(rule, depth + 1, nodes)? * f64::from(*min))
        }
    }
}

/// Least width including both reserved corners and all required modules.
pub fn minimum_width(rule: &Rule, corner: f32) -> Result<f32, GrammarError> {
    let exact = 2. * dimension(corner)? + inspect(rule, 0, &mut 0)?;
    // Round upward so a width returned by this API can fund the rule.
    let m = exact as f32;
    let m = if f64::from(m) < exact { m.next_up() } else { m };
    if m.is_finite() {
        Ok(m)
    } else {
        Err(GrammarError::InvalidDimension)
    }
}

#[derive(Clone, Default)]
struct Plan {
    width: f64,
    stretch: f64,
    parts: Vec<(u16, f32, f32)>,
}

impl Plan {
    fn remaining(&self, free: f64) -> f64 {
        (free - self.width - self.stretch).max(0.)
    }
    fn layout(self, free: f64, corner: f32) -> Layout {
        let residual = self.remaining(free);
        let fraction = if self.stretch > 0. {
            ((free - self.width) / self.stretch).clamp(0., 1.)
        } else {
            0.
        };
        let mut x = f64::from(corner) + residual * 0.5;
        let bays = self
            .parts
            .into_iter()
            .map(|(id, w, s)| {
                let width = f64::from(w) + fraction * f64::from(s);
                let bay = Bay {
                    id,
                    offset: (x + width * 0.5) as f32,
                    width: width as f32,
                };
                x += width;
                bay
            })
            .collect();
        Layout {
            bays,
            residual: residual as f32,
            complete: residual <= free * f64::from(f32::EPSILON),
        }
    }
}

// For any suffix, the occupied width and elastic capacity completely
// determine achievable coverage. Retain the first weighted representative.
#[derive(Default)]
struct Frontier {
    seen: BTreeSet<(u64, u64)>,
    plans: Vec<Plan>,
}
impl Frontier {
    fn add(&mut self, p: &Plan) -> Result<(), GrammarError> {
        if self.seen.insert((p.width.to_bits(), p.stretch.to_bits())) {
            if self.plans.len() >= MAX_STATES {
                return Err(GrammarError::SearchLimit);
            }
            self.plans.push(p.clone());
        }
        Ok(())
    }
}

struct Search {
    free: f64,
    seed: u64,
    remaining: usize,
}
impl Search {
    fn charge(&mut self, plans: &[Plan]) -> Result<(), GrammarError> {
        let n = 1 + plans.iter().map(|p| 1 + p.parts.len()).sum::<usize>();
        self.remaining = self
            .remaining
            .checked_sub(n)
            .ok_or(GrammarError::SearchLimit)?;
        Ok(())
    }
    fn random(&mut self) -> u64 {
        self.seed = self.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let x = (self.seed ^ (self.seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let y = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        y ^ (y >> 31)
    }
    fn expand(&mut self, rule: &Rule, mut plans: Vec<Plan>) -> Result<Vec<Plan>, GrammarError> {
        self.charge(&plans)?;
        match rule {
            Rule::Module { id, width, stretch } => {
                plans.retain(|p| p.width + f64::from(*width) <= self.free);
                for p in &mut plans {
                    if p.parts.len() >= MAX_BAYS {
                        return Err(GrammarError::SearchLimit);
                    }
                    p.parts.push((*id, *width, *stretch));
                    p.width += f64::from(*width);
                    p.stretch += f64::from(*stretch);
                }
            }
            Rule::Sequence(seq) => {
                for group in seq {
                    plans = self.expand(group, plans)?;
                    if plans.is_empty() {
                        break;
                    }
                }
            }
            Rule::Choose(options) => {
                let mut out = Frontier::default();
                let mut order: Vec<_> = options.iter().collect();
                let mut total: u64 = options.iter().map(|(w, _)| u64::from(*w)).sum();
                while !order.is_empty() {
                    let mut draw = self.random() % total;
                    let mut k = 0;
                    while draw >= u64::from(order[k].0) {
                        draw -= u64::from(order[k].0);
                        k += 1;
                    }
                    let (w, child) = order.swap_remove(k);
                    total -= u64::from(*w);
                    self.charge(&plans)?;
                    let paths = self.expand(child, plans.clone())?;
                    self.charge(&paths)?;
                    for p in &paths {
                        out.add(p)?;
                    }
                }
                plans = out.plans;
            }
            Rule::Repeat { rule, min, max } => {
                let mut out = Frontier::default();
                for n in 0..=*max {
                    if n >= *min {
                        self.charge(&plans)?;
                        for p in &plans {
                            out.add(p)?;
                        }
                    }
                    if n == *max || plans.is_empty() {
                        break;
                    }
                    plans = self.expand(rule, plans)?;
                }
                plans = out.plans;
            }
        }
        Ok(plans)
    }
}

/// Find the complete derivation with smallest residual. Mandatory modules
/// are never dropped. An infeasible required prefix returns TooNarrow.
pub fn fit(rule: &Rule, width: f32, corner: f32, seed: u64) -> Result<Layout, GrammarError> {
    let free = gap(width, corner)?;
    if inspect(rule, 0, &mut 0)? > free {
        return Err(GrammarError::TooNarrow);
    }
    let mut search = Search {
        free,
        seed,
        remaining: MAX_WORK,
    };
    let candidates = search.expand(rule, vec![Plan::default()])?;
    let best = candidates
        .into_iter()
        .min_by(|a, b| {
            a.remaining(free)
                .total_cmp(&b.remaining(free))
                .then_with(|| b.width.total_cmp(&a.width))
        })
        .ok_or(GrammarError::TooNarrow)?;
    Ok(best.layout(free, corner))
}

/// Fast path for uniform rigid bays. The residual is split equally between
/// end strips. A short wall can fit zero such bays.
pub fn regular(width: f32, corner: f32, pitch: f32) -> Result<Layout, GrammarError> {
    let free = gap(width, corner)?;
    if dimension(pitch)? == 0. {
        return Err(GrammarError::InvalidDimension);
    }
    let count = (free / f64::from(pitch)).floor() as usize;
    if count > MAX_BAYS {
        return Err(GrammarError::SearchLimit);
    }
    let occupied = count as f64 * f64::from(pitch);
    let residual = free - occupied;
    let start = f64::from(corner) + residual * 0.5;
    let bays = (0..count)
        .map(|i| Bay {
            id: 0,
            offset: (start + (i as f64 + 0.5) * f64::from(pitch)) as f32,
            width: pitch,
        })
        .collect();
    Ok(Layout {
        bays,
        residual: residual as f32,
        complete: residual <= free * f64::from(f32::EPSILON),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bay(id: u16, width: f32, stretch: f32) -> Rule {
        Rule::Module { id, width, stretch }
    }
    fn repeat(rule: Rule, min: u16, max: u16) -> Rule {
        Rule::Repeat {
            rule: Box::new(rule),
            min,
            max,
        }
    }

    #[test]
    fn mandatory_groups_reserve_both_corners_and_the_suffix() {
        let rule = Rule::Sequence(vec![
            bay(1, 1., 0.),
            repeat(
                Rule::Choose(vec![(9, bay(2, 3., 0.)), (1, bay(3, 2., 0.))]),
                1,
                6,
            ),
            bay(4, 1., 0.),
        ]);
        assert_eq!(minimum_width(&rule, 0.5), Ok(5.));
        assert_eq!(fit(&rule, 4.99, 0.5, 42), Err(GrammarError::TooNarrow));
        for seed in 0..50 {
            let fitted = fit(&rule, 7., 0.5, seed).unwrap();
            assert!(fitted.complete);
            assert_eq!(
                fitted.bays.iter().map(|b| b.id).collect::<Vec<_>>(),
                [1, 3, 3, 4]
            );
        }
    }

    #[test]
    fn bounded_fillers_share_gap_and_preserve_leftover() {
        let rule = Rule::Sequence(vec![bay(1, 1., 0.5), bay(2, 2., 0.), bay(3, 1., 1.5)]);
        let full = fit(&rule, 6., 0.5, 0).unwrap();
        assert!(full.complete);
        assert_eq!(
            full.bays.iter().map(|b| b.width).collect::<Vec<_>>(),
            [1.25, 2., 1.75]
        );
        let partial = fit(&rule, 8., 0.5, 0).unwrap();
        assert!(!partial.complete);
        assert_eq!(partial.residual, 1.);
        assert_eq!(partial.bays[0].offset, 1.75);
        assert_eq!(partial.bays[2].offset, 5.75);
    }

    #[test]
    fn repeat_spacing_matches_fast_path_and_reported_threshold() {
        let rule = repeat(bay(0, 1.25, 0.), 0, 256);
        for i in 1..150 {
            let w = i as f32 * 0.75;
            assert_eq!(fit(&rule, w, 0.25, 7), regular(w, 0.25, 1.25));
        }
        let mandatory = repeat(bay(0, 0.31, 0.), 5, 10);
        let threshold = minimum_width(&mandatory, 0.12).unwrap();
        assert!(fit(&mandatory, threshold, 0.12, 7).unwrap().complete);
        assert_eq!(
            fit(&mandatory, threshold.next_down(), 0.12, 7),
            Err(GrammarError::TooNarrow)
        );
    }

    #[test]
    fn choices_are_seeded_and_weighted_for_equal_fits() {
        let alt = Rule::Choose(vec![(1, bay(1, 1., 0.)), (3, bay(2, 1., 0.))]);
        let rule = repeat(alt, 6, 6);
        let mut rare = 0;
        for seed in 0..512 {
            let a = fit(&rule, 6., 0., seed).unwrap();
            assert_eq!(a, fit(&rule, 6., 0., seed).unwrap());
            rare += a.bays.iter().filter(|p| p.id == 1).count();
        }
        assert!((625..900).contains(&rare));
    }

    #[test]
    fn validates_dimensions_and_fails_closed_on_search_limits() {
        assert_eq!(
            regular(5., 0., f32::NAN),
            Err(GrammarError::InvalidDimension)
        );
        assert_eq!(regular(5., 0., 1e-10), Err(GrammarError::SearchLimit));
        assert_eq!(
            fit(&Rule::Choose(vec![(0, bay(0, 1., 0.))]), 2., 0., 0),
            Err(GrammarError::InvalidRule)
        );
        assert_eq!(
            minimum_width(&repeat(bay(0, 1., 0.), 2, 1), 0.),
            Err(GrammarError::InvalidRule)
        );
        let mut nested = bay(0, 1., 0.);
        for _ in 0..40 {
            nested = repeat(nested, 0, 1);
        }
        assert_eq!(fit(&nested, 4., 0., 0), Err(GrammarError::SearchLimit));
        let expensive = repeat(repeat(bay(0, 1., 0.), 0, 512), 0, 512);
        assert_eq!(fit(&expensive, 512., 0., 1), Err(GrammarError::SearchLimit));
    }
}
