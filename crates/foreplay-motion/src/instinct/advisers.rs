// SPDX-License-Identifier: MPL-2.0
//! Local body networks, in Terra (land), Powder (snow), Aqua (water) order.
use super::{Instinct, SkeletonJointMap};
use crate::{
    comfort::Body,
    skeleton::{Globals, Skeleton},
};
use bevy_math::{Quat, Vec3};
use std::path::Path;

fn weights(w: [f32; 3]) -> Option<[f32; 3]> {
    let w = w.map(|x| if x.is_finite() { x.clamp(0., 1.) } else { 0. });
    let sum = w.iter().sum::<f32>();
    (sum > 1e-6).then(|| w.map(|x| x / sum))
}

/// One per actor. Advances only when the caller steps the simulation.
#[derive(Clone, Copy, Default, Debug)]
pub struct AdviserRoute(Option<[f32; 3]>);

impl AdviserRoute {
    /// A 90 ms exponential response after the first valid sample. Missing
    /// surface data preserves the last choice. A new actor defaults to land.
    pub fn step(&mut self, target: [f32; 3], dt_s: f32) -> [f32; 3] {
        let previous = self.0.unwrap_or([1., 0., 0.]);
        let Some(goal) = weights(target) else {
            return previous;
        };
        let mut next = goal;
        if self.0.is_some() {
            if !(dt_s.is_finite() && dt_s > 0.) {
                return previous;
            }
            let t = -(-dt_s / 0.09).exp_m1();
            next = std::array::from_fn(|i| previous[i] + t * (goal[i] - previous[i]));
            // Stop evaluating a fading adviser once its share is negligible.
            for i in 0..3 {
                if goal[i] == 0. && next[i] < 1e-4 {
                    next[i] = 0.;
                }
            }
            next = weights(next).unwrap_or(goal);
        }
        self.0 = Some(next);
        next
    }
}

/// Immutable specialist networks. Share this across actors. Training and
/// loading happen outside the simulation loop.
pub struct AdviserBank([Instinct; 3]);

impl AdviserBank {
    pub const FILES: [&'static str; 3] = ["terra-v3.bin", "powder-v3.bin", "aqua-v3.bin"];
    pub const TAGS: [&'static str; 3] = ["Terra v3", "Powder v3", "Aqua v3"];

    /// Check the recorded role so a swapped file cannot silently steer a pose.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let read = |i: usize| {
            let p = dir.join(Self::FILES[i]);
            let bytes = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            Instinct::from_bytes(&bytes)
                .filter(|net| net.sources.lines().next() == Some(Self::TAGS[i]))
                .ok_or_else(|| format!("{}: expected {} FPINST01", p.display(), Self::TAGS[i]))
        };
        Ok(Self([read(0)?, read(1)?, read(2)?]))
    }

    /// Fuse predicted turns before solving constraints once. Quaternions are
    /// averaged in the hemisphere of the current plan, avoiding sign flips.
    pub fn advise(&self, sk: &Skeleton, body: &Body, share: f32, route: [f32; 3], g: &mut Globals) {
        let Some(w) = weights(route) else { return };
        if !share.is_finite() || share <= 0. {
            return;
        }
        if let Some(i) = w.iter().position(|&x| x == 1.) {
            self.0[i].advise(sk, body, share.min(1.), g);
            return;
        }
        let anchors: Vec<_> = sk
            .parents
            .iter()
            .enumerate()
            .map(|(i, p)| p.map_or(g.rot[i], |j| g.rot[j].inverse() * g.rot[i]))
            .collect();
        Instinct::advise_with(sk, body, share.min(1.), g, |hips, tips, out| {
            self.blend(sk, hips, tips, w, &anchors, out)
        });
    }

    fn blend(
        &self,
        sk: &Skeleton,
        hips: (Vec3, Quat),
        tips: [Vec3; 5],
        weights: [f32; 3],
        anchors: &[Quat],
        out: &mut [Quat],
    ) {
        let map = SkeletonJointMap::build(sk);
        let mut next = vec![Quat::IDENTITY; sk.len()];
        out.fill(Quat::from_xyzw(0., 0., 0., 0.));
        for (model, w) in self.0.iter().zip(weights) {
            if w <= 0. {
                continue;
            }
            model.pose_into(hips, tips, &map, &mut next);
            for ((q, &pose), &ref_q) in out.iter_mut().zip(&next).zip(anchors) {
                *q = *q + pose * if pose.dot(ref_q) < 0. { -w } else { w };
            }
        }
        for (q, &anchor) in out.iter_mut().zip(anchors) {
            *q = if q.length_squared() > 1e-8 {
                q.normalize()
            } else {
                anchor
            };
        }
    }
}

/// Per-actor correction history for a continuous sequence on one skeleton.
/// Reset after a warp or a change of rig. Route weights still control the
/// locomotion plan. Only advice relative to that moving plan is filtered.
#[derive(Default, Clone, Debug)]
pub struct AdviserHistory {
    correction: Vec<Quat>,
    candidate: Globals,
    plan: Globals,
}

impl AdviserHistory {
    pub fn reset(&mut self) {
        self.correction.clear();
    }

    /// Invoke at the pose rate. A pure role, the first sample and dry handoffs
    /// exactly follow the stateless bank. A mixed water pose can otherwise
    /// flip the elbow pole even after the route has almost settled.
    #[allow(clippy::too_many_arguments)]
    pub fn advise(
        &mut self,
        bank: &AdviserBank,
        sk: &Skeleton,
        body: &Body,
        share: f32,
        route: [f32; 3],
        dt_s: f32,
        g: &mut Globals,
    ) {
        let Some(w) = weights(route) else {
            self.reset();
            return;
        };
        if !share.is_finite() || share <= 0. {
            self.reset();
            return;
        }
        if sk.is_empty()
            || g.pos.len() != sk.len()
            || g.rot.len() != sk.len()
            || g.pos.iter().any(|p| !p.is_finite())
            || g.rot
                .iter()
                .any(|q| !q.is_finite() || (q.length_squared() - 1.).abs() > 0.01)
        {
            self.reset();
            return;
        }
        self.plan.rot.clone_from(&g.rot);
        self.plan.pos.clone_from(&g.pos);
        bank.advise(sk, body, share, route, g);
        let water = w[2];
        if self.correction.len() == sk.len()
            && water > 0.
            && water < 1.
            && dt_s.is_finite()
            && dt_s > 0.
        {
            // 50 ms response. Release the filter smoothly over the last
            // 0.2% before the route snaps a fading adviser to zero.
            let carry = (-dt_s / 0.05).exp() * (water.min(1. - water) / 0.002).min(1.);
            self.settle(sk, body, g, carry);
        }
        self.correction.clear();
        self.correction.extend(
            self.plan
                .rot
                .iter()
                .zip(&g.rot)
                .map(|(a, b)| a.inverse() * *b),
        );
    }

    fn settle(&mut self, sk: &Skeleton, body: &Body, g: &mut Globals, carry: f32) {
        let plan = &self.plan;
        let [Some(lh), Some(rh), Some(lf), Some(rf), Some(head)] =
            super::TIPS.map(|name| sk.find(&[name]))
        else {
            return;
        };
        let Some(spine) = sk.find(&["Spine1"]) else {
            return;
        };
        let tips = [lh, rh, lf, rf, head];
        let next = &mut self.candidate;
        next.rot.clone_from(&g.rot);
        next.pos.clone_from(&g.pos);
        for j in 1..sk.len() {
            let wanted = plan.rot[j].inverse() * g.rot[j];
            next.rot[j] = (plan.rot[j] * self.correction[j].slerp(wanted, 1. - carry)).normalize();
            if let Some(p) = sk.parents[j] {
                next.pos[j] = next.pos[p] + next.rot[p] * sk.offsets[j];
            }
        }
        // FK preserves lengths. Re-establish the moving end targets and
        // retain the original solved pose if the filtered one cannot reach.
        body.reach(
            next,
            &body.chain(spine, head),
            head,
            plan.pos[head],
            &[head],
        );
        super::bring(sk, body, tips.map(|j| plan.pos[j]), next);
        for &j in &tips[..4] {
            body.spin(next, j, plan.rot[j] * next.rot[j].inverse());
        }
        if tips
            .iter()
            .all(|&j| next.pos[j].distance(plan.pos[j]) <= 0.012)
            && next.rot.iter().all(|q| q.is_finite())
            && next.pos.iter().all(|p| p.is_finite())
        {
            std::mem::swap(next, g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn single_and_blended_identical_advisers_preserve_the_same_plan() {
        use crate::instinct::{IN, OUT, axes};
        let sk = crate::own::skeleton();
        let body = Body::human(&sk);
        let clip = crate::own::walk(&crate::own::Style::default());
        let mut original = Globals::default();
        sk.fk(clip.root[7], &clip.rot[7], &mut original);
        let rest = axes(Quat::IDENTITY);
        let net = Instinct {
            mean: [0.; IN],
            scale: [1.; IN],
            sizes: vec![IN, OUT],
            layers: vec![(vec![0.; IN * OUT], (0..OUT).map(|j| rest[j % 6]).collect())],
            sources: String::new(),
        };
        let mut direct = original.clone();
        net.advise(&sk, &body, 0.5, &mut direct);
        let bank = AdviserBank([net.clone(), net.clone(), net]);
        for weights in [[0., 1., 0.], [0.2, 0.3, 0.5]] {
            let mut routed = original.clone();
            bank.advise(&sk, &body, 0.5, weights, &mut routed);
            for (a, b) in direct.pos.iter().zip(&routed.pos) {
                assert!(a.distance(*b) < 1e-4);
            }
        }
        let mut history = AdviserHistory::default();
        for w in [[0., 1., 0.], [0., 0., 1.], [1., 0., 0.], [0.4, 0.6, 0.]] {
            let mut mixing = original.clone();
            history.advise(
                &bank,
                &sk,
                &body,
                0.5,
                [0., 0.5, 0.5],
                1. / 30.,
                &mut mixing,
            );
            let mut reference = original.clone();
            bank.advise(&sk, &body, 0.5, w, &mut reference);
            let mut endpoint = original.clone();
            history.advise(&bank, &sk, &body, 0.5, w, 1. / 30., &mut endpoint);
            assert_eq!(endpoint.rot, reference.rot);
            assert_eq!(endpoint.pos, reference.pos);
        }
        let mut incomplete = original.clone();
        incomplete.rot.pop();
        history.advise(
            &bank,
            &sk,
            &body,
            0.5,
            [0., 0.5, 0.5],
            1. / 30.,
            &mut incomplete,
        );
        assert!(history.correction.is_empty());
        assert_eq!(incomplete.rot.len(), sk.len() - 1);
        assert_eq!(incomplete.pos, original.pos);
        let mut stopped = original.clone();
        history.advise(
            &bank,
            &sk,
            &body,
            0.,
            [0., 0.5, 0.5],
            1. / 30.,
            &mut stopped,
        );
        assert!(history.correction.is_empty());
        assert_eq!(stopped.rot, original.rot);
        let mut unchanged = original.clone();
        bank.advise(&sk, &body, 0.5, [0., f32::NAN, -1.], &mut unchanged);
        assert_eq!(unchanged.pos, original.pos);
    }

    #[test]
    fn route_is_time_based_and_survives_missing_data() {
        let mut a = AdviserRoute::default();
        assert_eq!(a.step([0., 1., 0.], 0.), [0., 1., 0.]);
        let mut b = a;
        let wa = a.step([0., 0., 1.], 0.05);
        b.step([0., 0., 1.], 0.025);
        let wb = b.step([0., 0., 1.], 0.025);
        assert!((wa[1] - wb[1]).abs() < 1e-6 && wa[1] > 0. && wa[1] < 1.);
        assert_eq!(a.step([f32::NAN, -1., 0.], 0.01), wa);
        assert_eq!(a.step([1., 0., 0.], 0.), wa);
        for _ in 0..130 {
            a.step([0., 0., 1.], 1. / 120.);
        }
        assert_eq!(a.step([0.; 3], 1.), [0., 0., 1.]);
    }
}
