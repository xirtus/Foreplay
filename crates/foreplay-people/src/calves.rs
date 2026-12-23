// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The calf's own shape. Averaged scans blur it into a tube; a real one
//! swells high at the back, inner head lower and fuller than the outer, and
//! narrows to the heel tendon.

use crate::basis::Basis;
use crate::body_layers::{BodyLayers, Muscle};
use crate::body_shape::{dot, ease, limb_joints, plateau, sub};
use crate::person::PersonRecipe;

/// Bulge at the back of an ordinary calf, as a share of its radius.
/// GUESS: set by eye against standing adults seen from the side.
const BULGE: f32 = 0.24;

/// How much calf muscle shows, left and right: 1 = an ordinary adult.
pub(crate) fn strength(recipe: &PersonRecipe) -> [f32; 2] {
    let l: &BodyLayers = &recipe.layers;
    let covered = 1.0 - 0.5 * ease(0.28, 0.48, recipe.body_fat);
    l.muscle(Muscle::Calves).map(|m| {
        // Strong bodies already have the girth; less muscle all over
        // means a flatter calf.
        let own = 1.0 + 0.2 * m + 0.2 * l.brawn.min(0.0) + 0.4 * (recipe.muscle - 1.0).min(0.0);
        own.clamp(0.3, 1.3) * covered
    })
}

/// Moves flesh of both lower legs to where the muscle sits. The girth stays
/// close to what it was: what the back gains, the front and sides give.
pub(crate) fn apply(skin: &mut [[f32; 3]], joints: &[[f32; 3]], strength: [f32; 2]) {
    let basis = Basis::builtin();
    let limbs = limb_joints();
    let mut moves = Vec::new();
    for (side, &amount) in strength.iter().enumerate() {
        let [_, knee, ankle] = limbs.legs[side];
        let (k, a) = (joints[knee], joints[ankle]);
        let axis = sub(a, k);
        let len2 = dot(axis, axis);
        // Away from the body's middle.
        let out = if basis.joint_rest[knee][0] < 0.0 {
            -1.0
        } else {
            1.0
        };
        let own = |i: usize| limbs.arm[i] < 0.05 && basis.base[i][0] * out > 0.0;
        let around = |p: [f32; 3]| {
            let d = sub(p, k);
            let t = dot(d, axis) / len2;
            (
                t,
                [d[0] - axis[0] * t, d[1] - axis[1] * t, d[2] - axis[2] * t],
            )
        };
        // The middle of the flesh and its radius, at the thickest place.
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for (i, &p) in skin.iter().enumerate() {
            let (t, r) = around(p);
            if own(i) && (0.24..0.34).contains(&t) {
                for (q, x) in [r[0], r[2]].into_iter().enumerate() {
                    lo[q] = lo[q].min(x);
                    hi[q] = hi[q].max(x);
                }
            }
        }
        if lo[0] > hi[0] {
            continue;
        }
        let mid = [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])];
        let radius = 0.25 * (hi[0] - lo[0] + hi[1] - lo[1]);
        let size = BULGE * amount * radius;
        for (i, &p) in skin.iter().enumerate() {
            let (t, r) = around(p);
            if !own(i) || !(-0.05..1.0).contains(&t) {
                continue;
            }
            let (x, z) = ((r[0] - mid[0]) * out, r[2] - mid[1]);
            let angle = x.atan2(-z); // 0 = back, positive = outside
            let lobe = |at: f32| (-((angle - at) / 0.75).powi(2)).exp();
            // The two heads, then the hollow over the tendon.
            let inner = lobe(-0.45) * plateau(0.0, 0.27, 0.32, 0.62, t);
            let outer = lobe(0.5) * plateau(-0.02, 0.23, 0.28, 0.54, t);
            let tendon = lobe(0.0) * plateau(0.46, 0.68, 0.76, 0.98, t);
            let rest = plateau(0.0, 0.25, 0.30, 0.60, t);
            let push = size * (0.8 * inner + 0.7 * outer - 0.35 * tendon - 0.22 * rest);
            if push != 0.0 {
                let n = x.hypot(z).max(1e-4);
                moves.push((i, [out * x / n * push, z / n * push]));
            }
        }
    }
    for (i, d) in moves {
        skin[i][0] += d[0];
        skin[i][2] += d[1];
    }
}
