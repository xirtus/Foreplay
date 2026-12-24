// SPDX-License-Identifier: MPL-2.0
//! Corals settle on rock where they find light and room.

use bevy_math::{Mat3, Quat, Vec3};
use foreplay_quarry::noise::{Rng, noise, smooth};

use crate::coral::Coral;
use crate::piece::Piece;

/// How a rock is settled.
#[derive(Clone, Debug, PartialEq)]
pub struct SettleSpec {
    pub seed: u64,
    /// How thick the reef is: 3 is a healthy one, about three corals to a square metre where the
    /// rock suits them. More of it adds corals and moves none.
    pub thick: f32,
    /// The largest, as a share of a grown colony.
    pub largest: f32,
    /// Where the current goes, level. Fans stand across it.
    pub current: Vec3,
    /// How much of each kind, in the order of [`Coral::ALL`]: 0 none, 1 usual.
    pub kinds: [f32; 10],
    /// How large the rock will be drawn: 2 is twice as large, and gets four times the corals.
    pub zoom: f32,
}

impl Default for SettleSpec {
    fn default() -> Self {
        Self {
            seed: 1,
            thick: 3.0,
            largest: 0.8,
            current: Vec3::new(0.3, 0.0, 1.0),
            kinds: [1.0; 10],
            zoom: 1.0,
        }
    }
}

/// One coral on the rock, in the rock's own space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settled {
    pub coral: Coral,
    /// Its number on this rock. It keeps it however thick the reef gets.
    pub id: u32,
    /// How late it came: 0 the first, 1 the last.
    pub late: f32,
    /// A number to choose among the colonies of this kind that you have grown.
    pub pick: u32,
    pub at: Vec3,
    pub turn: Quat,
    /// Scale for a colony of [`Coral::usual_size`].
    pub scale: f32,
    /// Multiply its colour by this.
    pub tint: f32,
}

/// How much a kind likes a place: `level` is 1 on flat ground and 0 on a wall.
fn likes(c: Coral, level: f32, light: f32) -> f32 {
    let sun = smooth(0.45, 0.80, light);
    let shade = 1.0 - smooth(0.35, 0.70, light);
    let flat = smooth(0.45, 0.85, level);
    let wall = smooth(0.75, 0.25, level.abs());
    match c {
        Coral::Staghorn => 1.5 * sun * flat,
        Coral::Table => 0.7 * sun * smooth(0.3, 0.7, level),
        Coral::Brain => 0.8 * sun * smooth(0.2, 0.7, level),
        Coral::Boulder => 0.9 * sun * flat,
        Coral::Pillar => 0.5 * sun * flat,
        Coral::Plate => 1.0 * smooth(0.25, 0.5, light) * smooth(0.0, 0.3, level) * (1.0 - flat),
        Coral::SeaFan => 1.1 * wall + 0.25 * flat,
        Coral::Plume => 0.7 * smooth(0.3, 0.6, light) * smooth(0.1, 0.5, level),
        Coral::TubeSponge => 0.8 * shade * smooth(-0.2, 0.2, level) + 0.15,
        Coral::BarrelSponge => 0.25 * flat,
    }
}

/// How far over the rock a kind spreads, how much of its own way up it keeps on a slope, and the
/// smallest worth drawing.
fn habit(c: Coral) -> (f32, f32, f32) {
    match c {
        Coral::Staghorn => (0.36, 0.8, 0.30),
        Coral::Table => (0.42, 0.95, 0.25),
        Coral::Brain => (0.46, 0.25, 0.15),
        Coral::Boulder => (0.46, 0.35, 0.15),
        Coral::Pillar => (0.40, 0.85, 0.30),
        Coral::Plate => (0.42, 0.7, 0.25),
        Coral::SeaFan => (0.26, 0.55, 0.35),
        Coral::Plume => (0.30, 0.7, 0.40),
        Coral::TubeSponge => (0.36, 0.55, 0.30),
        Coral::BarrelSponge => (0.44, 0.75, 0.30),
    }
}

/// Places tried on a square metre.
const TRIES: f32 = 60.0;
/// The thickest reef there is.
const THICKEST: f32 = 12.0;

/// Settle corals on a rock from [`crate::reef_rock`]. Largest first.
#[must_use]
pub fn settle(rock: &Piece, spec: &SettleSpec) -> Vec<Settled> {
    settle_where(rock, spec, &|_| 1.0)
}

/// The same, as thick at each place of the rock as `share` says: 0 none, 1 as the spec.
///
/// Every place is tried for itself and the first comer wins, so a change somewhere leaves the
/// corals elsewhere as they are.
#[must_use]
pub fn settle_where(rock: &Piece, spec: &SettleSpec, share: &dyn Fn(Vec3) -> f32) -> Vec<Settled> {
    let zoom = spec.zoom.max(0.01);
    let m = &rock.lods[0];
    let v = |i: u32| &m.vertices[i as usize];
    let pos = |i: u32| Vec3::from(v(i).pos);
    let mut sum = 0.0;
    let area: Vec<f32> = m
        .indices
        .chunks_exact(3)
        .map(|t| {
            let a = pos(t[0]);
            sum += 0.5 * (pos(t[1]) - a).cross(pos(t[2]) - a).length();
            sum
        })
        .collect();
    let across = Vec3::new(spec.current.x, 0.0, spec.current.z).normalize_or(Vec3::Z);
    let mut all = Rng::new(spec.seed ^ 0x5E77);
    let patch = all.offset();
    let base = all.next_u64();
    let (lo, hi) = rock.solid.bounds();
    let thick = spec.thick.clamp(0.0, THICKEST) / THICKEST;
    // when each place is reached, and in what order
    let tries = (sum * zoom * zoom * TRIES) as u32;
    let own = |i: u32| Rng::new(base ^ u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut order: Vec<(f32, u32)> = (0..tries)
        .map(|i| (own(i).f(), i))
        .filter(|(late, _)| *late < thick * 2.0)
        .collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<Settled> = Vec::new();
    let mut taken: Vec<(Vec3, f32)> = Vec::new();
    for (late, id) in order {
        let mut r = own(id);
        let _ = r.f();
        // big old colonies are few and came first
        let age = 1.0 - (late * THICKEST / 3.0).min(1.0);
        let at = r.f() * sum;
        let t = area.partition_point(|a| *a < at).min(area.len() - 1);
        let t = &m.indices[3 * t..3 * t + 3];
        let (mut a, mut b) = (r.f(), r.f());
        if a + b > 1.0 {
            (a, b) = (1.0 - a, 1.0 - b);
        }
        let w = [1.0 - a - b, a, b];
        let mix = |f: &dyn Fn(u32) -> Vec3| (0..3).map(|k| f(t[k]) * w[k]).sum::<Vec3>();
        let p = mix(&pos);
        if late >= thick * share(p) {
            continue;
        }
        let n = rock.solid.gradient(p);
        let n = (n + 0.4 * mix(&|i| Vec3::from(v(i).normal))).normalize_or(Vec3::Y);
        let light = mix(&|i| Vec3::splat(v(i).uv[1])).x;
        // sand buries what settles at the very foot
        if p.y * zoom < 0.06 || n.y < -0.25 || light < 0.08 {
            continue;
        }
        // a kind keeps to its own patches of the reef
        let weigh: [f32; 10] = std::array::from_fn(|k| {
            let c = Coral::ALL[k];
            let q = p * zoom * 0.75 + patch + Vec3::splat(c as u32 as f32 * 7.3);
            spec.kinds[k].max(0.0) * likes(c, n.y, light) * smooth(-0.35, 0.35, noise(q))
        });
        let mut pick = r.f() * weigh.iter().sum::<f32>().max(0.9);
        let Some(k) = weigh.iter().position(|w| {
            pick -= w;
            pick < 0.0
        }) else {
            continue;
        };
        let coral = Coral::ALL[k];
        let (spread, upright, least) = habit(coral);
        let least = least.min(spec.largest);
        let scale = least + (spec.largest - least) * (0.25 + 0.75 * age * age) * r.range(0.35, 1.0);
        // in the rock's own measure
        let scale = scale / zoom;
        let size = coral.usual_size() * scale;
        let foot = spread * size.x.max(size.z);
        if taken.iter().any(|(q, f)| {
            let e = 0.85 * (f + foot);
            q.distance_squared(p) < e * e
        }) {
            continue;
        }
        let up = n.lerp(Vec3::Y, upright).normalize_or(Vec3::Y);
        // the crown needs open water
        let room = |t: f32| {
            let q = p + up * size.y * t;
            // the grid ends close to the rock, and beyond it there is only more water
            rock.solid.sample(q) + q.distance(q.clamp(lo, hi))
        };
        if room(0.6) < 0.35 * foot || room(1.0) < 0.5 * foot {
            continue;
        }
        let face = if coral == Coral::SeaFan {
            across + 0.25 * r.dir()
        } else {
            r.dir()
        };
        let x = up.cross(face).normalize_or(up.any_orthonormal_vector());
        let turn = Quat::from_mat3(&Mat3::from_cols(x, up, x.cross(up)));
        // sunk until its foot meets the slope all round
        let lean = (1.0 - n.dot(up).clamp(0.0, 1.0)).sqrt();
        let sink = 0.03 * size.y + 0.45 * foot * lean + 0.10 * foot;
        taken.push((p, foot));
        out.push(Settled {
            coral,
            id,
            late,
            pick: (r.next_u64() >> 40) as u32,
            at: p - up * sink,
            turn,
            scale,
            tint: r.range(0.8, 1.2),
        });
    }
    out.sort_by(|a, b| b.scale.total_cmp(&a.scale));
    out
}
