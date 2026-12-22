// SPDX-License-Identifier: MPL-2.0
//! Impact glue: stored impulse per piece, a conserving spread over the bond graph and
//! deterministic strength variation.
//!
//! * A hit gives a piece an impulse (N*s). The hit is spread over the graph at once; on every
//!   hop a piece divides its share between itself (weight 1) and its neighbours (weight = link
//!   rate), so the total never changes.
//! * What a piece holds halves every `half_life` seconds of simulated time. Only new hits are
//!   spread, so the result does not depend on the tick length.
//! * A link breaks when the **sum** stored at its two ends is above its strength. Resting load
//!   never enters here; use the load-based `ConstraintKind::Glue` (or the stress solver of the
//!   run-time hierarchy) where weight should break things.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use bevy_math::Vec3;

use crate::constraint_graph::{
    ConstraintGraph, ConstraintKind, RigidBodyDesc, RigidWorld, RigidWorldConfig, stable_hash64,
};

/// Time and distance behaviour of impact glue.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlueSpread {
    /// Seconds until half of a stored impulse is gone; `<= 0` forgets after each tick.
    pub half_life: f32,
    /// Hops a hit travels.
    pub hops: u32,
}

impl Default for GlueSpread {
    fn default() -> Self {
        Self {
            half_life: 0.1,
            hops: 1,
        }
    }
}

/// Link of a [`GlueNetwork`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlueLink {
    pub a: u32,
    /// `None` = bonded to the world.
    pub b: Option<u32>,
    /// N*s; negative never breaks.
    pub strength: f32,
    /// Share passed to the neighbour per hop, 0..1.
    pub rate: f32,
    pub broken: bool,
}

/// Bond graph with stored impulses.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GlueNetwork {
    pub spread: GlueSpread,
    links: Vec<GlueLink>,
    /// Neighbour lists: `adj[start[i]..start[i + 1]]` = (neighbour, link).
    start: Vec<u32>,
    adj: Vec<(u32, u32)>,
    stored: Vec<f32>,
    /// Hits of this tick, not yet spread.
    fresh: Vec<f32>,
    any_fresh: bool,
    scratch: Vec<f32>,
}

fn unit(rate: f32) -> f32 {
    if rate.is_finite() {
        rate.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

impl GlueNetwork {
    /// Links with an end outside `0..nodes` or to themselves never carry anything.
    #[must_use]
    pub fn new(nodes: usize, links: Vec<GlueLink>, spread: GlueSpread) -> Self {
        let ends = |l: &GlueLink| {
            l.b.filter(|&b| b != l.a && (b as usize) < nodes && (l.a as usize) < nodes)
                .map(|b| (l.a, b))
        };
        let mut start = vec![0u32; nodes + 1];
        for (a, b) in links.iter().filter_map(ends) {
            start[a as usize + 1] += 1;
            start[b as usize + 1] += 1;
        }
        for i in 0..nodes {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut adj = vec![(0, 0); start[nodes] as usize];
        for (li, l) in links.iter().enumerate() {
            if let Some((a, b)) = ends(l) {
                for (x, y) in [(a, b), (b, a)] {
                    adj[fill[x as usize] as usize] = (y, li as u32);
                    fill[x as usize] += 1;
                }
            }
        }
        Self {
            spread,
            links,
            start,
            adj,
            stored: vec![0.0; nodes],
            fresh: vec![0.0; nodes],
            any_fresh: false,
            scratch: vec![0.0; nodes],
        }
    }

    #[must_use]
    pub fn links(&self) -> &[GlueLink] {
        &self.links
    }

    /// Stored impulse per piece, N*s.
    #[must_use]
    pub fn stored(&self) -> &[f32] {
        &self.stored
    }

    /// Sum of the two end impulses of a link.
    #[must_use]
    pub fn load(&self, link: usize) -> f32 {
        self.links.get(link).map_or(0.0, |l| {
            let s = |i: u32| self.stored.get(i as usize).copied().unwrap_or(0.0);
            s(l.a) + l.b.map_or(0.0, s)
        })
    }

    /// Give a piece an impact impulse (N*s). Bad values are ignored.
    pub fn hit(&mut self, node: usize, impulse: f32) {
        if let Some(f) = self.fresh.get_mut(node)
            && impulse.is_finite()
            && impulse > 0.0
        {
            *f += impulse;
            self.any_fresh = true;
        }
    }

    pub fn break_link(&mut self, link: usize) {
        if let Some(l) = self.links.get_mut(link) {
            l.broken = true;
        }
    }

    fn hop(&mut self) {
        self.scratch.fill(0.0);
        for i in 0..self.fresh.len() {
            let have = self.fresh[i];
            if have == 0.0 {
                continue;
            }
            let near = &self.adj[self.start[i] as usize..self.start[i + 1] as usize];
            let weight = |l: u32| {
                let l = &self.links[l as usize];
                if l.broken { 0.0 } else { unit(l.rate) }
            };
            let sum = 1.0 + near.iter().map(|&(_, l)| weight(l)).sum::<f32>();
            self.scratch[i] += have / sum;
            for &(n, l) in near {
                self.scratch[n as usize] += have * weight(l) / sum;
            }
        }
        std::mem::swap(&mut self.fresh, &mut self.scratch);
    }

    /// Advance the clock by `dt` seconds, take in the hits given since the last call and return
    /// the links that break now as `(link, load)`, in link order.
    pub fn step(&mut self, dt: f32) -> Vec<(usize, f32)> {
        let keep = if self.spread.half_life > 0.0 {
            (-dt.max(0.0) / self.spread.half_life).exp2()
        } else {
            0.0
        };
        for s in &mut self.stored {
            *s *= keep;
            if *s < 1e-12 {
                *s = 0.0;
            }
        }
        if !self.any_fresh {
            return Vec::new(); // decay alone never breaks a link
        }
        for _ in 0..self.spread.hops {
            self.hop();
        }
        for (s, f) in self.stored.iter_mut().zip(&mut self.fresh) {
            *s += std::mem::take(f);
        }
        self.any_fresh = false;
        let mut out = Vec::new();
        for i in 0..self.links.len() {
            let l = self.links[i];
            if l.broken || l.strength < 0.0 {
                continue;
            }
            let load = self.load(i);
            if load > l.strength {
                self.links[i].broken = true;
                out.push((i, load));
            }
        }
        out
    }
}

/// Deterministic strength factor with mean 1, uniform in `1 - variance ..= 1 + variance`.
/// Depends only on the seed and the link id, never on order.
#[must_use]
pub fn strength_factor(seed: u64, link_id: u64, variance: f32) -> f32 {
    let v = unit(variance);
    if v == 0.0 {
        return 1.0;
    }
    // Finaliser over the hash: FNV alone leaves the high bits weak for near equal ids.
    let mut h = stable_hash64(&[seed, link_id]);
    h = (h ^ (h >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    h = (h ^ (h >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    let u = (h >> 40) as f32 / 16_777_215.0;
    1.0 + v * (u * 2.0 - 1.0)
}

/// Why no strength fits a pair of drop heights.
#[derive(Clone, Copy, Debug, PartialEq, Error, Serialize, Deserialize)]
pub enum CalibrateError {
    #[error(
        "the drop heights must satisfy 0 < survives < breaks (got {survives} m and {breaks} m)"
    )]
    Heights { survives: f32, breaks: f32 },
    #[error("no impact glue with a positive strength; build the graph with GlueModel::Impact")]
    NoGlue,
    #[error("the body never hit the ground with a loaded link; check that it is not anchored")]
    NoImpact,
    #[error(
        "the drop from {breaks} m loads the glue no harder than the one from {survives} m; \
         move the heights further apart"
    )]
    TooClose { survives: f32, breaks: f32 },
}

/// Outcome of [`calibrate_glue`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GlueCalibration {
    /// Multiply every strength by this ([`crate::constraint_graph::OverrideAction::ScaleStrength`]).
    pub scale: f32,
    /// Highest `load / strength` with the present strengths at both heights.
    pub ratio_survives: f32,
    pub ratio_breaks: f32,
}

/// Highest `load / strength` over all links when the unbroken object falls `height` metres
/// (lowest bounding sphere to ground) onto flat ground.
fn drop_ratio(
    graph: &ConstraintGraph,
    bodies: &[RigidBodyDesc],
    config: &RigidWorldConfig,
    height: f32,
) -> f32 {
    let low = bodies
        .iter()
        .map(|b| b.position.y - b.radius)
        .fold(f32::INFINITY, f32::min);
    let mut lifted = bodies.to_vec();
    for b in &mut lifted {
        b.position.y += height - low;
        b.linear_velocity = Vec3::ZERO;
        b.angular_velocity = Vec3::ZERO;
    }
    let mut hard = graph.clone();
    let mut strength = Vec::new();
    for c in hard.constraints.values_mut() {
        if let ConstraintKind::ImpactGlue { strength: s, .. } = &mut c.kind {
            strength.push(*s);
            *s = -1.0;
        }
    }
    let config = RigidWorldConfig {
        ground_y: Some(0.0),
        ..*config
    };
    let mut w = RigidWorld::new(&hard, &lifted, config);
    let g = config.gravity.length().max(1e-3);
    let time = (2.0 * height / g).sqrt() * 1.2 + 0.3;
    let mut worst = 0.0f32;
    for _ in 0..(time / config.dt.max(1e-4)).ceil() as u32 {
        w.step();
        for (i, s) in strength.iter().enumerate() {
            if *s > 0.0 {
                worst = worst.max(w.glue().load(i) / s);
            }
        }
    }
    worst
}

/// Find the factor for all impact glue strengths so that the object survives a drop from
/// `survives` metres and breaks from `breaks` metres.
///
/// Fused glue is rigid until its first link gives way, so the load up to that moment does not
/// depend on the strength: two drops of the unbroken object give the answer, no search needed.
/// The scale is the geometric mean of both limits.
///
/// # Errors
/// [`CalibrateError`].
pub fn calibrate_glue(
    graph: &ConstraintGraph,
    bodies: &[RigidBodyDesc],
    config: &RigidWorldConfig,
    survives: f32,
    breaks: f32,
) -> Result<GlueCalibration, CalibrateError> {
    if !(survives > 0.0 && breaks > survives && breaks.is_finite()) {
        return Err(CalibrateError::Heights { survives, breaks });
    }
    if !graph
        .constraints
        .values()
        .any(|c| matches!(c.kind, ConstraintKind::ImpactGlue { strength, .. } if strength > 0.0))
    {
        return Err(CalibrateError::NoGlue);
    }
    let lo = drop_ratio(graph, bodies, config, survives);
    let hi = drop_ratio(graph, bodies, config, breaks);
    if hi <= 0.0 || lo <= 0.0 {
        return Err(CalibrateError::NoImpact);
    }
    if hi <= lo * 1.01 {
        return Err(CalibrateError::TooClose { survives, breaks });
    }
    Ok(GlueCalibration {
        scale: (lo * hi).sqrt(),
        ratio_survives: lo,
        ratio_breaks: hi,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calibrated_glue_survives_two_metres_and_breaks_at_five() {
        use crate::constraint_graph::{
            ConstraintOverride, ConstraintSelector, GlueDefaults, OverrideAction,
        };
        use crate::fracture_asset::{FractureMaterial, FractureRecipe, FractureSet, box_geo};
        let geo = box_geo(Vec3::splat(-0.4), Vec3::splat(0.4));
        let mut recipe = FractureRecipe::new(1, FractureMaterial::concrete(), 3);
        recipe.glue = GlueDefaults {
            variance: 0.3,
            ..recipe.glue
        };
        let set = FractureSet::build(&geo, &recipe);
        let mut graph = set.constraint_graph();
        let bodies = set.rigid_bodies();
        let cfg = RigidWorldConfig::default();
        let c = calibrate_glue(&graph, &bodies, &cfg, 2.0, 5.0).unwrap();
        graph.apply_override(&ConstraintOverride {
            selector: ConstraintSelector::All,
            action: OverrideAction::ScaleStrength(c.scale),
        });
        let low = bodies
            .iter()
            .map(|b| b.position.y - b.radius)
            .fold(f32::INFINITY, f32::min);
        for hz in [30.0, 60.0, 240.0] {
            let broken = |h: f32| {
                let mut b = bodies.clone();
                b.iter_mut().for_each(|b| b.position.y += h - low);
                let mut w = RigidWorld::new(
                    &graph,
                    &b,
                    RigidWorldConfig {
                        dt: 1.0 / hz,
                        ground_y: Some(0.0),
                        ..cfg
                    },
                );
                w.run((1.5 * hz) as u64);
                w.break_log().len()
            };
            assert_eq!(broken(2.0), 0, "{hz} Hz {c:?}");
            assert!(broken(5.0) > 0, "{hz} Hz {c:?}");
        }
        assert!(calibrate_glue(&graph, &bodies, &cfg, 5.0, 2.0).is_err());
        assert_eq!(
            calibrate_glue(&ConstraintGraph::new(), &bodies, &cfg, 2.0, 5.0),
            Err(CalibrateError::NoGlue)
        );
    }

    fn link(a: u32, b: u32, strength: f32, rate: f32) -> GlueLink {
        GlueLink {
            a,
            b: Some(b),
            strength,
            rate,
            broken: false,
        }
    }

    #[test]
    fn worked_example_loads_800_and_500() {
        let net = |ab, ac| {
            GlueNetwork::new(
                3,
                vec![link(0, 1, ab, 1.0), link(0, 2, ac, 0.25)],
                GlueSpread::default(),
            )
        };
        let mut n = net(-1.0, -1.0);
        n.hit(0, 900.0);
        n.step(1.0 / 60.0);
        for (got, want) in n.stored().iter().zip([400.0, 400.0, 100.0]) {
            assert!((got - want).abs() <= want * 1e-3, "{got} {want}");
        }
        assert!((n.load(0) - 800.0).abs() < 0.8 && (n.load(1) - 500.0).abs() < 0.5);
        // The weaker link breaks although the stronger one carries more.
        let mut n = net(1000.0, 450.0);
        n.hit(0, 900.0);
        let broken = n.step(1.0 / 60.0);
        assert_eq!(broken.len(), 1);
        assert_eq!(broken[0].0, 1);
    }

    #[test]
    fn quick_hits_add_up_and_slow_hits_do_not() {
        for hz in [30.0f32, 50.0, 100.0, 240.0] {
            for (gap, breaks) in [(0.02f32, true), (1.0, false)] {
                let mut n =
                    GlueNetwork::new(2, vec![link(0, 1, 100.0, 1.0)], GlueSpread::default());
                n.hit(0, 60.0);
                assert!(n.step(1.0 / hz).is_empty());
                let ticks = (gap * hz).round().max(1.0) as u32;
                let mut broke = false;
                for i in 1..=ticks {
                    if i == ticks {
                        n.hit(0, 60.0);
                    }
                    broke |= !n.step(1.0 / hz).is_empty();
                }
                assert_eq!(broke, breaks, "{hz} Hz, gap {gap}");
            }
        }
    }

    /// 10 x 10 x 10 block, varied rates.
    fn block(hops: u32) -> GlueNetwork {
        let id = |x: u32, y: u32, z: u32| x + 10 * (y + 10 * z);
        let mut l = Vec::new();
        for z in 0..10 {
            for y in 0..10 {
                for x in 0..10 {
                    let r = 0.1 + 0.09 * ((x * 7 + y * 3 + z) % 10) as f32;
                    if x < 9 {
                        l.push(link(id(x, y, z), id(x + 1, y, z), -1.0, r));
                    }
                    if y < 9 {
                        l.push(link(id(x, y, z), id(x, y + 1, z), -1.0, r));
                    }
                    if z < 9 {
                        l.push(link(id(x, y, z), id(x, y, z + 1), -1.0, r));
                    }
                }
            }
        }
        GlueNetwork::new(
            1000,
            l,
            GlueSpread {
                half_life: 0.1,
                hops,
            },
        )
    }

    #[test]
    fn total_impulse_is_conserved_over_10_hops_and_1000_bodies() {
        let mut n = block(10);
        let mut given = 0.0f64;
        for i in (0..1000).step_by(37) {
            n.hit(i, 10.0 + i as f32);
            given += 10.0 + i as f64;
        }
        n.step(1.0 / 60.0);
        let have: f64 = n.stored().iter().map(|&v| f64::from(v)).sum();
        assert!((have - given).abs() < given * 1e-4, "{have} {given}");
        assert!(n.stored().iter().filter(|v| **v > 0.0).count() > 900);
    }

    #[test]
    fn variance_keeps_the_mean_and_repeats() {
        let f: Vec<f32> = (0..10_000).map(|i| strength_factor(9, i, 0.8)).collect();
        let mean = f.iter().sum::<f32>() / 10_000.0;
        assert!((mean - 1.0).abs() < 0.03, "{mean}");
        let (lo, hi) = f
            .iter()
            .fold((9.0f32, 0.0f32), |(l, h), &v| (l.min(v), h.max(v)));
        assert!((0.2..0.25).contains(&lo) && (1.75..=1.8001).contains(&hi));
        assert!(
            (0..10_000).all(|i| strength_factor(9, i, 0.8).to_bits() == f[i as usize].to_bits())
        );
        assert_eq!(strength_factor(9, 4, 0.0), 1.0);
    }

    #[test]
    fn bad_values_do_not_poison_the_network() {
        let mut n = GlueNetwork::new(
            2,
            vec![
                link(0, 1, 10.0, f32::NAN),
                link(0, 7, 1.0, 1.0),
                link(1, 1, 1.0, 1.0),
            ],
            GlueSpread::default(),
        );
        n.hit(0, f32::NAN);
        n.hit(0, -5.0);
        n.hit(99, 5.0);
        assert!(n.step(0.01).is_empty());
        n.hit(0, 5.0);
        n.step(0.01);
        assert!(n.stored().iter().all(|v| v.is_finite()));
    }

    #[test]
    #[ignore = "timing, run in release"]
    fn spread_timing() {
        let mut n = block(10);
        let mut best = f64::INFINITY;
        for _ in 0..200 {
            n.hit(444, 100.0);
            n.hit(3, 100.0);
            let t = std::time::Instant::now();
            n.step(1.0 / 60.0);
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        eprintln!(
            "1000 bodies, {} links, 10 hops: {best:.4} ms",
            n.links().len()
        );
        assert!(best < 0.2);
    }
}
