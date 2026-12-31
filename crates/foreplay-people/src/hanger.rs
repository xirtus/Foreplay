// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Dressing somebody again and again while their clothes are being chosen.
//!
//! A [`Hanger`] remembers how things hung after each garment, so that another
//! jacket does not take the shirt off again. What it is doing can be watched,
//! and called off when something else was picked meanwhile.

use foreplay_anatomy::pose::PoseSpec;

use crate::closet::Garment;
use crate::person::{Person, PersonError};
use crate::wardrobe::Dressed;

/// Seconds of cloth between two looks.
const STEP: f32 = 1.0 / 60.0;
/// Standard cloth solver substep rate (Hz), matching `foreplay_drape::Cloth::new`.
const DEFAULT_CLOTH_RATE: f32 = 1200.0;
/// Steps for the arms to come down in, and to stand still for afterwards.
const DOWN: usize = 36;
const STILL: usize = 30;
/// Minimum still frames before kinetic-energy early-out in [`Hanger::hang`].
const STILL_MIN: usize = 10;
/// Maximum per-vertex speed (m/s) considered settled for kinetic-energy early-out.
const STILL_SPEED_THRESH: f32 = 0.035;
/// Measured Pareto-optimal zero-crossing coarse multigrid defaults (`0` crossings across
/// all 18 sweep points on `[skirt, tank top]` + `[skirt, t-shirt]`): `0.060 m` coarse edge
/// refines via [`Dressed::finer`] to exact `0.030 m` mesh density (`~1,312` verts vs `1,382`
/// baseline), `600 Hz` CFL coarse rate halves substeps & body-BVH queries, `20` arm-drop
/// steps eliminate the earlier 16-step armpit crossings, KE-gated coarse still (`3..=6`)
/// exits once fabric rests, and `3` fine steps settle at full `1200 Hz`.
const COARSE_EDGE_MAX: f32 = 0.060;
const COARSE_RATE: f32 = 600.0;
const DOWN_COARSE: usize = 20;
const STILL_COARSE: usize = 6;
const STILL_COARSE_MIN: usize = 3;
const REFINE_STEPS: usize = 3;

/// Tuning parameters for [`Hanger::hang_multigrid_tuned`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultigridTuning {
    /// Coarse cloth triangle edge length (metres) used during `wear_seen` + arm drop + coarse still.
    pub coarse_edge: f32,
    /// Solver substep rate (Hz) during the coarse phase; restored to `1200.0` before `finer`.
    pub coarse_rate: f32,
    /// Arm-drop frames on the coarse mesh (`>= 1`).
    pub down_steps: usize,
    /// Maximum still frames on the coarse mesh before refinement.
    pub still_steps: usize,
    /// Minimum coarse still frames before kinetic-energy early-out is allowed.
    pub still_min_steps: usize,
    /// Fine settle frames at `1200.0 Hz` after [`Dressed::finer`].
    pub refine_steps: usize,
    /// Per-vertex speed threshold (m/s) for kinetic-energy early-out (`0.0` disables early-out).
    pub settle_speed_thresh: f32,
}

impl MultigridTuning {
    /// Default proven zero-crossing tuning for `target_edge` (metres).
    #[must_use]
    pub fn for_target(target_edge: f32) -> Self {
        let target = if target_edge.is_finite() { target_edge.max(0.012) } else { 0.030 };
        let mut coarse_edge = if target <= COARSE_EDGE_MAX {
            (target * 2.0).clamp(0.024, COARSE_EDGE_MAX)
        } else {
            target
        };
        if target < coarse_edge && !(target < coarse_edge * 0.75) {
            coarse_edge = target;
        }
        let coarse_rate =
            (COARSE_RATE * (COARSE_EDGE_MAX / coarse_edge)).clamp(540.0, DEFAULT_CLOTH_RATE);
        Self {
            coarse_edge,
            coarse_rate,
            down_steps: DOWN_COARSE,
            still_steps: STILL_COARSE,
            still_min_steps: STILL_COARSE_MIN,
            refine_steps: REFINE_STEPS,
            settle_speed_thresh: STILL_SPEED_THRESH,
        }
    }

    fn normalized(self) -> Self {
        let coarse_edge = if self.coarse_edge.is_finite() {
            self.coarse_edge.max(0.012)
        } else {
            COARSE_EDGE_MAX
        };
        let coarse_rate = if self.coarse_rate.is_finite() {
            self.coarse_rate.clamp(120.0, DEFAULT_CLOTH_RATE)
        } else {
            COARSE_RATE
        };
        let down_steps = self.down_steps.max(1);
        let still_steps = self.still_steps;
        let still_min_steps = self.still_min_steps.min(still_steps);
        let settle_speed_thresh = if self.settle_speed_thresh.is_finite() {
            self.settle_speed_thresh.max(0.0)
        } else {
            STILL_SPEED_THRESH
        };
        Self {
            coarse_edge,
            coarse_rate,
            down_steps,
            still_steps,
            still_min_steps,
            refine_steps: self.refine_steps,
            settle_speed_thresh,
        }
    }
}

impl Default for MultigridTuning {
    fn default() -> Self {
        Self::for_target(0.030)
    }
}

/// What is seen of the dressing.
#[derive(Clone, Copy, Debug)]
pub struct Moment<'a> {
    pub dressed: &'a Dressed,
    /// How they stand now.
    pub pose: &'a PoseSpec,
    /// 0 to 1.
    pub done: f32,
}

/// Dresses one person after another; quick when little has changed.
#[derive(Clone, Debug, Default)]
pub struct Hanger {
    /// The body it is all for, in the pose of being dressed.
    body: Vec<[f32; 3]>,
    shoes: f32,
    edge: f32,
    /// Target fine edge and tuning when `on` / `settled` were produced by multigrid hanging.
    multigrid_tuning: Option<(f32, MultigridTuning)>,
    /// Cached arm-drop trajectory `(target_pose, steps, frames)` for `self.body`,
    /// eliminating redundant `Person::pose` skinnings during garment swaps.
    down_cache: Option<(PoseSpec, usize, Vec<(PoseSpec, Vec<[f32; 3]>)>)>,
    /// After each garment (in the dressing pose, always stored at `DEFAULT_CLOTH_RATE`).
    on: Vec<(Garment, Dressed)>,
    /// Final settled outfit + exact target pose, so re-dyeing skips both `person.pose` and settle steps.
    settled: Option<(PoseSpec, Dressed)>,
}

/// Cut and hung alike; colours do not matter.
fn alike(a: &Garment, b: &Garment) -> bool {
    a.design == b.design && a.fabric == b.fabric
}

fn body_moved(prev: &[[f32; 3]], next: &[[f32; 3]], chin: f32) -> bool {
    prev.len() != next.len()
        || prev.iter().zip(next).any(|(a, b)| (a[1] < chin || b[1] < chin) && (0..3).any(|k| (a[k] - b[k]).abs() > 0.0004))
}

/// True when every cloth vertex moves slower than `max_speed` (m/s).
fn cloth_settled(cloth: &foreplay_drape::Cloth, max_speed: f32) -> bool {
    let thresh_sq = max_speed * max_speed;
    cloth.speed.iter().all(|v| v.length_squared() < thresh_sq)
}

impl Hanger {
    fn ensure_down_poses(
        &mut self,
        person: &Person,
        pose: &PoseSpec,
        steps: usize,
    ) -> Result<&[(PoseSpec, Vec<[f32; 3]>)], PersonError> {
        let steps = steps.max(1);
        let hit = self.down_cache.as_ref().is_some_and(|(cached_pose, cached_steps, frames)| {
            cached_pose == pose && *cached_steps == steps && frames.len() == steps
        });
        if !hit {
            let mut frames = Vec::with_capacity(steps);
            for k in 1..=steps {
                let s = k as f32 / steps as f32;
                let p = Dressed::towards(pose, s * s * (3.0 - 2.0 * s));
                let b = person.pose(&p)?;
                frames.push((p, b));
            }
            self.down_cache = Some((pose.clone(), steps, frames));
        }
        Ok(&self.down_cache.as_ref().expect("down_cache populated").2)
    }

    /// Hangs `sewn`, inner first, on `person`, who ends up standing in `pose`. `shoes` is how
    /// high theirs reach over the floor, or 0; `edge` how coarse the cloth is cut, metres (0.03 is
    /// quick). `see` is shown every step; when it says `false` nothing comes back.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn hang(&mut self, person: &Person, pose: &PoseSpec, sewn: &[Garment], shoes: f32, edge: f32, see: &mut dyn FnMut(Moment) -> bool) -> Result<Option<Dressed>, PersonError> {
        let start = Dressed::towards(pose, 0.0);
        let body = person.pose(&start)?;
        // Faces change all the time, and no garment lies on one.
        let chin = person.height_m * 0.80;
        let moved = body_moved(&self.body, &body, chin);
        if moved {
            self.down_cache = None;
        }
        if moved || self.shoes != shoes || self.edge != edge || self.multigrid_tuning.is_some() {
            (self.body, self.shoes, self.edge, self.multigrid_tuning) = (body, shoes, edge, None);
            self.on.clear();
            self.settled = None;
        }
        let still = self.on.iter().zip(sewn).take_while(|((g, _), s)| alike(g, s)).count();
        if still < self.on.len() || still < sewn.len() {
            self.settled = None;
        }
        self.on.truncate(still);
        if still == sewn.len() && let Some((ref end_pose, ref final_d)) = self.settled {
            if end_pose == pose {
                if !see(Moment { dressed: final_d, pose, done: 1.0 }) {
                    return Ok(None);
                }
                return Ok(Some(final_d.clone()));
            }
            self.settled = None;
        }
        let all = (sewn.len() * 34 + DOWN + STILL) as f32;
        let mut now = 0.0;
        let mut d = match self.on.last() {
            Some((_, d)) => d.clone(),
            None => {
                let mut d = Dressed::new(person)?;
                if shoes > 0.0 {
                    d.leave_room_for_shoes(shoes);
                }
                d
            }
        };
        for (i, g) in sewn.iter().enumerate().skip(still) {
            let mut k = 0.0;
            let design = foreplay_drape::Design { edge: edge.max(0.012), ..g.design };
            let went_on = d.wear_seen(&design, &g.fabric, &mut |d| {
                k += 1.0;
                now = (i as f32 * 34.0 + f32::min(k, 34.0)) / all;
                see(Moment { dressed: d, pose: &start, done: now })
            });
            if !went_on {
                return Ok(None);
            }
            self.on.push((*g, d.clone()));
        }
        {
            let frames = self.ensure_down_poses(person, pose, DOWN)?;
            let settle_total = (DOWN + STILL) as f32;
            for (idx, (p, b)) in frames.iter().enumerate() {
                let k = idx + 1;
                let done = now + (1.0 - now) * k as f32 / settle_total;
                d.step(b, STEP);
                if !see(Moment { dressed: &d, pose: p, done }) {
                    return Ok(None);
                }
            }
            let (final_pose, final_body) = frames.last().expect("DOWN >= 1");
            for s in 1..=STILL {
                d.step(final_body, STEP);
                let early_done = s >= STILL_MIN && cloth_settled(&d.cloth, STILL_SPEED_THRESH);
                let done = if early_done || s == STILL {
                    1.0
                } else {
                    now + (1.0 - now) * (DOWN + s) as f32 / settle_total
                };
                if !see(Moment { dressed: &d, pose: final_pose, done }) {
                    return Ok(None);
                }
                if early_done {
                    break;
                }
            }
        }
        self.settled = Some((pose.clone(), d.clone()));
        Ok(Some(d))
    }

    /// Two-level coarse-to-fine hanger: dresses and drops the arms on a coarser cloth
    /// (`coarse_edge <= 0.060 m`) at a CFL-scaled coarse solver rate (`600 Hz`), restores
    /// `1200 Hz`, then subdivides once via [`Dressed::finer`] when halving moves strictly
    /// closer to `target_edge` and settles at `pose`. Keeps `self.on` coarse for fast garment
    /// swaps and caches both arm-drop body poses and the refined result.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn hang_multigrid(
        &mut self,
        person: &Person,
        pose: &PoseSpec,
        sewn: &[Garment],
        shoes: f32,
        target_edge: f32,
        see: &mut dyn FnMut(Moment) -> bool,
    ) -> Result<Option<Dressed>, PersonError> {
        let tuning = MultigridTuning::for_target(target_edge);
        self.hang_multigrid_tuned(person, pose, sewn, shoes, target_edge, tuning, see)
    }

    /// As [`Self::hang_multigrid`], using explicit [`MultigridTuning`] parameters.
    ///
    /// Always restores `d.cloth.rate` to `1200.0 Hz` before [`Dressed::finer`] and before
    /// returning `Ok(Some(d))`.
    ///
    /// # Errors
    /// As [`Person::pose`].
    pub fn hang_multigrid_tuned(
        &mut self,
        person: &Person,
        pose: &PoseSpec,
        sewn: &[Garment],
        shoes: f32,
        target_edge: f32,
        tuning: MultigridTuning,
        see: &mut dyn FnMut(Moment) -> bool,
    ) -> Result<Option<Dressed>, PersonError> {
        let target = if target_edge.is_finite() { target_edge.max(0.012) } else { 0.030 };
        let tuning = tuning.normalized();
        let coarse_edge = tuning.coarse_edge;
        let coarse_rate = tuning.coarse_rate;
        let down_steps = tuning.down_steps;
        let still_steps = tuning.still_steps;
        let still_min = tuning.still_min_steps;
        let refine = target < coarse_edge * 0.75;
        let refine_steps = if refine { tuning.refine_steps.max(1) } else { 0 };
        let speed_thresh = tuning.settle_speed_thresh;

        let start = Dressed::towards(pose, 0.0);
        let body = person.pose(&start)?;
        let chin = person.height_m * 0.80;
        let moved = body_moved(&self.body, &body, chin);
        if moved {
            self.down_cache = None;
        }
        let key = Some((target, tuning));
        if moved || self.shoes != shoes || self.edge != coarse_edge || self.multigrid_tuning != key
        {
            (self.body, self.shoes, self.edge, self.multigrid_tuning) =
                (body, shoes, coarse_edge, key);
            self.on.clear();
            self.settled = None;
        }
        let still = self.on.iter().zip(sewn).take_while(|((g, _), s)| alike(g, s)).count();
        if still < self.on.len() || still < sewn.len() {
            self.settled = None;
        }
        self.on.truncate(still);
        if still == sewn.len() && let Some((ref end_pose, ref final_d)) = self.settled {
            if end_pose == pose {
                if !see(Moment { dressed: final_d, pose, done: 1.0 }) {
                    return Ok(None);
                }
                return Ok(Some(final_d.clone()));
            }
            self.settled = None;
        }
        let coarse_total = down_steps + still_steps;
        let settle_total = coarse_total + refine_steps;
        let all = (sewn.len() * 34 + settle_total) as f32;
        let mut now = 0.0;
        let mut d = match self.on.last() {
            Some((_, d)) => d.clone(),
            None => {
                let mut d = Dressed::new(person)?;
                if shoes > 0.0 {
                    d.leave_room_for_shoes(shoes);
                }
                d
            }
        };
        for (i, g) in sewn.iter().enumerate().skip(still) {
            let mut k = 0.0;
            let design = foreplay_drape::Design { edge: coarse_edge, ..g.design };
            d.cloth.rate = coarse_rate;
            let went_on = d.wear_seen(&design, &g.fabric, &mut |d| {
                k += 1.0;
                now = (i as f32 * 34.0 + f32::min(k, 34.0)) / all;
                see(Moment { dressed: d, pose: &start, done: now })
            });
            if !went_on {
                return Ok(None);
            }
            d.cloth.rate = DEFAULT_CLOTH_RATE;
            self.on.push((*g, d.clone()));
        }
        {
            let frames = self.ensure_down_poses(person, pose, down_steps)?;
            d.cloth.rate = coarse_rate;
            for (idx, (p, b)) in frames.iter().enumerate() {
                let k = idx + 1;
                let is_final = k == down_steps && still_steps == 0 && refine_steps == 0;
                let done = if is_final {
                    1.0
                } else {
                    now + (1.0 - now) * k as f32 / settle_total as f32
                };
                d.step(b, STEP);
                if is_final {
                    d.cloth.rate = DEFAULT_CLOTH_RATE;
                }
                if !see(Moment { dressed: &d, pose: p, done }) {
                    return Ok(None);
                }
            }
            let (final_pose, final_body) = frames.last().expect("down_steps >= 1");
            for s in 1..=still_steps {
                d.step(final_body, STEP);
                let early_done = s >= still_min && cloth_settled(&d.cloth, speed_thresh);
                let is_final = refine_steps == 0 && (early_done || s == still_steps);
                let done = if is_final {
                    1.0
                } else {
                    now + (1.0 - now) * (down_steps + s) as f32 / settle_total as f32
                };
                if is_final {
                    d.cloth.rate = DEFAULT_CLOTH_RATE;
                }
                if !see(Moment { dressed: &d, pose: final_pose, done }) {
                    return Ok(None);
                }
                if early_done {
                    break;
                }
            }
            // Always restore standard 1200 Hz rate before finer() and before returning.
            d.cloth.rate = DEFAULT_CLOTH_RATE;
            if refine {
                d.finer();
                for r in 1..=refine_steps {
                    let done = if r == refine_steps {
                        1.0
                    } else {
                        now + (1.0 - now) * (coarse_total + r) as f32 / settle_total as f32
                    };
                    d.step(final_body, STEP);
                    if !see(Moment { dressed: &d, pose: final_pose, done }) {
                        return Ok(None);
                    }
                }
            }
        }
        debug_assert_eq!(d.cloth.rate, DEFAULT_CLOTH_RATE);
        self.settled = Some((pose.clone(), d.clone()));
        Ok(Some(d))
    }
}

/// Cuts the cloth finer where it hangs and lets it settle; `see` as in [`Hanger::hang`].
///
/// # Errors
/// As [`Person::pose`].
pub fn finish(mut d: Dressed, person: &Person, pose: &PoseSpec, see: &mut dyn FnMut() -> bool) -> Result<Option<Dressed>, PersonError> {
    let body = person.pose(pose)?;
    d.finer();
    for _ in 0..8 {
        d.step(&body, STEP);
        if !see() {
            return Ok(None);
        }
    }
    Ok(Some(d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::closet::garment;
    use crate::{Motion, PersonRecipe};
    use foreplay_drape::Fabric;

    #[test]
    fn another_colour_and_another_shirt_do_not_start_over() {
        let p = Person::new(&PersonRecipe::woman(1, 1.70, 60.0)).unwrap();
        let pose = Motion::Idle.pose(&p.anatomy, 0.0);
        let mut h = Hanger::default();
        let skirt = *garment("skater skirt").unwrap();
        let top = *garment("tank top").unwrap();
        let mut looks = 0;
        let mut hang = |h: &mut Hanger, sewn: &[Garment]| {
            looks = 0;
            let d = h.hang(&p, &pose, sewn, 0.0, 0.045, &mut |_| { looks += 1; true }).unwrap().unwrap();
            assert_eq!((d.worn.len(), d.cloth.crossings()), (sewn.len(), 0));
            looks
        };
        let first = hang(&mut h, &[skirt, top]);
        let dyed = hang(&mut h, &[skirt.dyed([0.9, 0.0, 0.3]), top]);
        assert_eq!(dyed, 1);
        let other = hang(&mut h, &[skirt, *garment("t-shirt").unwrap()]);
        assert!(dyed < other && other < first, "{first} {dyed} {other}");
        // Called off, and what was on before is still there.
        assert!(h.hang(&p, &pose, &[skirt, top], 0.0, 0.045, &mut |_| false).unwrap().is_none());
        assert_eq!(h.on.len(), 1);
        // Pose change invalidates the settled cache (must not return stale arms-down cloth).
        let _ = hang(&mut h, &[skirt, top]);
        let mut raised = pose.clone();
        raised.rotate("humerus.L", [0.0, 0.0, 1.0], 70.0);
        let after_raise = hang(&mut h, &[skirt, top]);
        assert_eq!(after_raise, 1);
        let mut looks_r = 0;
        let _ = h.hang(&p, &raised, &[skirt, top], 0.0, 0.045, &mut |_| { looks_r += 1; true }).unwrap().unwrap();
        assert!(looks_r > 1, "raised pose must re-settle, got {looks_r} look(s)");
    }

    #[test]
    fn multigrid_hangs_cleanly_with_zero_crossings() {
        let p = Person::new(&PersonRecipe::woman(1, 1.70, 60.0)).unwrap();
        let pose = Motion::Idle.pose(&p.anatomy, 0.0);
        let mut h = Hanger::default();
        let skirt = *garment("skater skirt").unwrap();
        let top = *garment("tank top").unwrap();
        let tee = *garment("t-shirt").unwrap();
        let hang = |h: &mut Hanger, sewn: &[Garment]| {
            let mut looks = 0;
            let d = h
                .hang_multigrid(&p, &pose, sewn, 0.0, 0.030, &mut |_| {
                    looks += 1;
                    true
                })
                .unwrap()
                .unwrap();
            assert_eq!((d.worn.len(), d.cloth.crossings()), (sewn.len(), 0));
            assert!((d.cloth.rate - DEFAULT_CLOTH_RATE).abs() < 1e-3, "rate not restored: {}", d.cloth.rate);
            assert!(!d.cloth.tris.is_empty());
            looks
        };
        let first = hang(&mut h, &[skirt, top]);
        assert!(h.down_cache.is_some());
        let dyed = hang(&mut h, &[skirt.dyed([0.9, 0.0, 0.3]), top]);
        assert_eq!(dyed, 1);
        let other = hang(&mut h, &[skirt, tee]);
        assert!(dyed < other && other < first, "{first} {dyed} {other}");
        // Cancel mid-way leaves cached coarse skirt intact.
        assert!(
            h.hang_multigrid(&p, &pose, &[skirt, top], 0.0, 0.030, &mut |_| false)
                .unwrap()
                .is_none()
        );
        assert_eq!(h.on.len(), 1);
    }

    #[test]
    fn down_cache_invalidates_on_body_change_and_rate_restores_without_refine() {
        let [a, b] = [60.0, 90.0].map(|kg| Person::new(&PersonRecipe::woman(1, 1.70, kg)).unwrap());
        let pose = Motion::Idle.pose(&a.anatomy, 0.0);
        let mut h = Hanger::default();

        // Non-refining target_edge (0.050 >= 0.060 * 0.75) still restores DEFAULT_CLOTH_RATE.
        let d_a = h
            .hang_multigrid(&a, &pose, &[], 0.0, 0.050, &mut |_| true)
            .unwrap()
            .unwrap();
        assert!((d_a.cloth.rate - DEFAULT_CLOTH_RATE).abs() < 1e-3);
        let cached_a = h.down_cache.as_ref().expect("down_cache populated").2[0].1.clone();

        // Switching to a heavier body must invalidate and recompute down_cache.
        let d_b = h
            .hang_multigrid(&b, &pose, &[], 0.0, 0.050, &mut |_| true)
            .unwrap()
            .unwrap();
        assert!((d_b.cloth.rate - DEFAULT_CLOTH_RATE).abs() < 1e-3);
        let cached_b = &h.down_cache.as_ref().expect("down_cache repopulated").2[0].1;
        assert_ne!(cached_a, *cached_b, "stale down_cache was replayed on a different body");

        // Kinetic-energy settlement predicate invariants.
        let mut cloth = foreplay_drape::Cloth::new();
        assert!(cloth_settled(&cloth, STILL_SPEED_THRESH));
        cloth.speed = vec![bevy_math::Vec3::new(0.01, -0.01, 0.01)];
        assert!(cloth_settled(&cloth, STILL_SPEED_THRESH));
        assert!(!cloth_settled(&cloth, 0.0));
        cloth.speed.push(bevy_math::Vec3::new(0.05, 0.0, 0.0));
        assert!(!cloth_settled(&cloth, STILL_SPEED_THRESH));
        cloth.speed = vec![bevy_math::Vec3::NAN];
        assert!(!cloth_settled(&cloth, STILL_SPEED_THRESH));
    }

    #[test]
    fn clothes_go_along_onto_another_body() {
        let [a, b] = [60.0, 90.0].map(|kg| Person::new(&PersonRecipe::woman(1, 1.70, kg)).unwrap());
        let mut d = Dressed::new(&a).unwrap();
        d.wear_loose(&garment("skater skirt").unwrap().design, &Fabric::TWILL);
        let was = d.cloth.at.clone();
        let wide = |p: &[bevy_math::Vec3]| p.iter().map(|p| p.x).fold(0.0, f32::max);
        d.moved_onto(&b.pose(&Dressed::towards(&PoseSpec::rest(), 0.0)).unwrap());
        assert!(wide(&d.cloth.at) > wide(&was) + 0.005);
        assert!(d.cloth.at.iter().zip(&was).all(|(a, b)| a.distance(*b) < 0.25));
    }
}
