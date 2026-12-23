// SPDX-License-Identifier: MPL-2.0
//! What bikes leave on a trail: where each rider's two wheels ran, how hard they pressed, where they
//! braked and skidded, and where they were in the air.
//!
//! Every rider takes the trail once. The bends set how fast they can go, legs and gravity how fast
//! they come out, brakes how late they slow down. They enter a bend wide, cut it close at its middle
//! and let the bike run out again; the back wheel takes the shorter way. Over a jump there is no
//! track from the lip to the landing, and a deep one where both wheels come down.

use super::paths::LandPath;

const GRAVITY: f32 = 9.81;
/// Metres between two places of a [`Ride`].
pub const EVERY_M: f32 = 0.25;
/// From axle to axle.
const WHEELBASE: f32 = 1.08;
/// Fastest on the flat, and what legs and brakes do, m/s and m/s2.
const TOP: f32 = 9.5;
const LEGS: f32 = 1.3;
const BRAKES: f32 = 3.8;

/// The two wheels at one place of the trail.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tyres {
    /// Across the trail from its middle, metres, positive to the same side as [`RouteStation::bank`](super::RouteStation).
    pub front: f32,
    pub rear: f32,
    /// How deep they press: 0 in the air, 1 rolling, more where they land.
    pub press: f32,
    /// How hard the brakes bite, 0 to 1, and whether the back wheel slides, 0 to 1.
    pub brake: f32,
    pub skid: f32,
    pub speed: f32,
}

/// Someone who rode here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rider {
    /// 1 takes bends as fast as the tyres hold.
    pub nerve: f32,
    /// How much of the width they use for a round line, 0 to 1.
    pub line: f32,
    pub seed: u32,
}

impl Rider {
    /// The `k`-th rider of a trail: no two alike.
    #[must_use]
    pub fn number(k: u32, seed: u32) -> Self {
        let c = |q: u32| chance(seed ^ 0x51ed, k.wrapping_mul(16).wrapping_add(q));
        Self { nerve: 0.72 + 0.36 * c(0), line: 0.35 + 0.65 * c(1), seed: seed.wrapping_add(k.wrapping_mul(7919)) }
    }
}

fn chance(seed: u32, k: u32) -> f32 {
    let mut v = seed.wrapping_mul(0x9e37_79b9) ^ k.wrapping_mul(0x85eb_ca6b);
    v = (v ^ (v >> 15)).wrapping_mul(0x2c1b_3c6d);
    v = (v ^ (v >> 12)).wrapping_mul(0x297a_2d39);
    (v ^ (v >> 15)) as f32 / u32::MAX as f32
}

/// Smooth noise along a line, -1 to 1.
fn sway(seed: u32, x: f32) -> f32 {
    let i = libm::floorf(x);
    let t = x - i;
    let at = |k: f32| chance(seed, (k as i32) as u32) * 2.0 - 1.0;
    let e = t * t * (3.0 - 2.0 * t);
    at(i) + (at(i + 1.0) - at(i)) * e
}

/// The mean over `reach` places to both sides, twice, so that nothing has corners.
fn soften(a: &[f32], reach: usize) -> Vec<f32> {
    let once = |a: &[f32]| -> Vec<f32> {
        let mut sum = Vec::with_capacity(a.len() + 1);
        sum.push(0.0f32);
        for v in a {
            sum.push(sum[sum.len() - 1] + v);
        }
        (0..a.len())
            .map(|i| {
                let (lo, hi) = (i.saturating_sub(reach), (i + reach + 1).min(a.len()));
                (sum[hi] - sum[lo]) / (hi - lo) as f32
            })
            .collect()
    };
    once(&once(a))
}

/// One rider's way over a trail, a place every [`EVERY_M`].
#[must_use]
pub fn ride(path: &LandPath, rider: Rider) -> Vec<Tyres> {
    let st = &path.stations;
    let Some(end) = st.last().map(|s| s.along_m).filter(|e| *e > EVERY_M && st.len() > 1) else { return Vec::new() };
    let n = (end / EVERY_M) as usize + 1;
    let mut k = 0;
    let (mut bend, mut grade, mut bank) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
    for i in 0..n {
        let s = i as f32 * EVERY_M;
        while k + 2 < st.len() && st[k + 1].along_m < s {
            k += 1;
        }
        let (a, b) = (&st[k], &st[k + 1]);
        let t = ((s - a.along_m) / (b.along_m - a.along_m).max(1e-4)).clamp(0.0, 1.0);
        bend[i] = a.curvature + (b.curvature - a.curvature) * t;
        grade[i] = a.grade + (b.grade - a.grade) * t;
        bank[i] = a.bank + (b.bank - a.bank) * t;
    }
    let near = soften(&bend, 5);
    let wide = soften(&bend, 26);

    // the line: close to the inside at the middle of a bend, wide before and after it; a banked
    // turn holds the wheels further up
    let room = (path.half_width_m - 0.10).max(0.05);
    let mut front: Vec<f32> = (0..n)
        .map(|i| {
            let s = i as f32 * EVERY_M;
            let cut = (near[i] - 0.85 * wide[i]) * 5.5 * rider.line;
            let berm = -near[i] * (bank[i].abs() * 4.0).min(1.0) * 4.0;
            let own = 0.42 * sway(rider.seed, s / 5.5) + 0.16 * sway(rider.seed ^ 91, s / 1.7);
            room * libm::tanhf(cut + berm + own)
        })
        .collect();
    front = soften(&front, 3);

    // how fast: what the bends allow, what the legs give on the way there, what the brakes take
    let holds = |i: usize| {
        let side = 0.62 + 0.8 * bank[i].abs().min(0.8);
        rider.nerve * libm::sqrtf(side * GRAVITY / near[i].abs().max(1e-3))
    };
    let mut speed: Vec<f32> = (0..n).map(|i| holds(i).clamp(2.2, TOP * rider.nerve)).collect();
    speed[0] = speed[0].min(3.0);
    for i in 1..n {
        let push = LEGS - GRAVITY * grade[i] - 0.012 * speed[i - 1] * speed[i - 1];
        speed[i] = speed[i].min(libm::sqrtf((speed[i - 1] * speed[i - 1] + 2.0 * push * EVERY_M).max(4.0)));
    }
    let mut brake = vec![0.0f32; n];
    for i in (0..n - 1).rev() {
        let most = libm::sqrtf(speed[i + 1] * speed[i + 1] + 2.0 * (BRAKES * rider.nerve + GRAVITY * grade[i]).max(0.6) * EVERY_M);
        if speed[i] > most {
            speed[i] = most;
        }
    }
    for i in 0..n - 1 {
        let slows = (speed[i] * speed[i] - speed[i + 1] * speed[i + 1]) / (2.0 * EVERY_M) - GRAVITY * grade[i] - 0.012 * speed[i] * speed[i];
        brake[i] = (slows / BRAKES).clamp(0.0, 1.0);
    }
    let brake = soften(&brake, 2);

    // the back wheel follows the front one and cuts the bend; one that slides steps out
    let mut out = Vec::with_capacity(n);
    let mut rear = front[0];
    for i in 0..n {
        rear += (front[i] - rear) * (EVERY_M / WHEELBASE);
        let eager = chance(rider.seed, 4000 + (i / 40) as u32) > 0.45;
        let skid = if eager { ((brake[i] - 0.62) / 0.25).clamp(0.0, 1.0) } else { 0.0 };
        let inside = 0.5 * WHEELBASE * WHEELBASE * near[i];
        let slip = -0.10 * skid * near[i].signum() * (near[i].abs() * 12.0).min(1.0);
        out.push(Tyres { front: front[i], rear: rear + inside + slip, press: 1.0, brake: brake[i], skid, speed: speed[i] });
    }

    // jumps: whoever is fast enough flies, everyone else rolls over
    for j in &path.jumps {
        let at = |s: f32| ((s / EVERY_M).max(0.0) as usize).min(n - 1);
        let pace = speed[at(j.lip_m)] / j.speed_mps.max(0.1);
        if pace < 0.55 && !j.gap {
            continue;
        }
        // too slow lands short, too fast lands long
        let flight = (j.knuckle_m - j.lip_m) * (0.90 + 0.22 * rider.nerve * pace.clamp(0.7, 1.15));
        let down = j.lip_m + flight + 0.25;
        for i in at(j.lip_m)..=at(down + 2.4) {
            let s = i as f32 * EVERY_M;
            let t = &mut out[i];
            if s < down {
                *t = Tyres { press: 0.0, brake: 0.0, skid: 0.0, ..*t };
            } else {
                // both wheels hit within half a metre, and the tyres spread
                t.press = 1.0 + 1.5 * libm::expf(-(s - down) / 0.7);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::jump::{JumpLine, PlacedJump};
    use super::super::paths::PathKind;
    use super::super::route::RouteStation;
    use super::*;
    use bevy_math::{Vec2, Vec3};

    /// Straight, a tight bend to the positive side, straight again with a jump.
    fn trail() -> LandPath {
        let mut stations = Vec::new();
        let (mut at, mut way) = (Vec2::ZERO, 0.0f32);
        for i in 0..400 {
            let s = i as f32 * 0.5;
            let curvature = if (60.0..72.0).contains(&s) { 0.22 } else { 0.0 };
            way += curvature * 0.5;
            let t = Vec2::from_angle(way);
            at += t * 0.5;
            stations.push(RouteStation { center: Vec3::new(at.x, 0.0, at.y), tangent: t, along_m: s, grade: 0.0, bank: 0.0, curvature, half_width_m: 0.55, cut_m: 0.0, upslope_m2: [0.0; 2], ditch_m2: [0.0; 2], bridge: false, wear: 1.0 });
        }
        LandPath { kind: PathKind::Bike, half_width_m: 0.55, length_m: 199.5, stations, jumps: vec![PlacedJump::new(&JumpLine::default(), 120.0, 0.0, true)], ledges: Vec::new() }
    }

    #[test]
    fn they_brake_before_the_bend_cut_it_and_fly_over_the_gap() {
        let p = trail();
        for k in 0..6 {
            let r = ride(&p, Rider::number(k, 5));
            let at = |s: f32| r[(s / EVERY_M) as usize];
            assert!(r.iter().all(|t| t.front.abs() <= 0.56 && t.rear.abs() < 0.75 && t.speed > 1.9 && t.speed < 12.0));
            let hardest = (0..r.len()).max_by(|&a, &b| r[a].brake.total_cmp(&r[b].brake)).unwrap_or(0) as f32 * EVERY_M;
            assert!((44.0..62.0).contains(&hardest), "rider {k} brakes hardest at {hardest} m");
            // the back wheel runs closer to the inside
            let bend: f32 = (250..285).map(|i| r[i].rear - r[i].front).sum::<f32>() / 35.0;
            assert!(bend > 0.05, "{bend}");
            let j = &p.jumps[0];
            assert!(at(0.5 * (j.lip_m + j.knuckle_m)).press == 0.0 && at(j.lip_m - 1.0).press == 1.0);
            assert!(r.iter().any(|t| t.press > 2.0), "a hard landing");
        }
        assert_ne!(ride(&p, Rider::number(0, 5)), ride(&p, Rider::number(1, 5)));
    }
}
