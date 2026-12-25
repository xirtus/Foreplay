//! The head of a leopard, painted where photographs have it. Places are on the
//! lion's face, onto which [`crate::mask`] carries them; the spots keep the
//! size they have on the leopard.

use crate::cat_coat::{BLACK, WHITE};
use crate::coat::{Skin, Spot, noise, smooth};
use crate::lion_coat::near;
use crate::mask;
use crate::plan::{bone, dice};
use crate::wild_coat::{Place, blend};
use bevy_math::{Vec2, Vec3, vec2, vec3};

/// How far outside the nearest spot a place is, in steps from spot to spot:
/// ovals of many sizes that point away from the middle of the face.
fn spots(at: Vec2, seed: u64) -> f32 {
    let mut best = f32::MAX;
    let home = at.floor();
    for i in 0..25 {
        let n = home + vec2((i % 5) as f32, (i / 5) as f32) - Vec2::splat(2.0);
        let key = (n.x as i64 as u64).wrapping_mul(73_856_093) ^ (n.y as i64 as u64).wrapping_mul(19_349_663);
        let own = |j: u64| dice(seed + j, key);
        // Every other row stands half a step aside.
        let aside = if n.y.rem_euclid(2.0) < 1.0 { 0.0 } else { 0.5 };
        let mid = n + vec2(aside + 0.62 * own(1), 0.62 * own(2));
        let away = Vec2::from_angle(mid.y.atan2(mid.x) + 1.3 * (own(3) - 0.5));
        let off = at - mid;
        let (along, across) = (off.dot(away), off.perp_dot(away));
        let size = 0.18 + 0.15 * own(4);
        best = best.min((along * (0.62 + 0.3 * own(5)) * (1.0 + 0.8 * smooth(9.0, 15.0, mid.length()))).hypot(across) - size);
    }
    best
}

impl Skin {
    pub(crate) fn leopard_head(&self, p: &Place, own: Vec3) -> Spot {
        let m = mask::as_lion(mask::LEOPARD, own);
        let m = vec3(m.x.max(0.0), m.y, m.z);
        let nose = match self.lion_nose(p, m, vec3(0.200, 0.100, 0.080), 0.35) {
            Ok(nose) if p.on == bone::HEAD => return nose,
            Ok(_) => -9.0,
            Err(far) => far,
        };
        let fine = noise(own / 3.4, self.seed + 1);
        let some = noise(own / 10.0, self.seed + 2);
        let ragged = p.w * 1.6 + some * 2.0;
        let buff = vec3(0.570, 0.375, 0.195).lerp(vec3(0.480, 0.330, 0.180), self.tint);
        let pale = vec3(0.640, 0.540, 0.400);
        let mut c = buff * (1.0 + 0.4 * p.mottle + 0.10 * fine);
        let mut hair = 3.0 + 6.0 * smooth(-90.0, -260.0, m.y);

        // Paler down the cheeks and at the temples.
        let cheek = smooth(52.0, 78.0, m.x + ragged) * smooth(120.0, 70.0, m.z);
        blend(&mut c, pale, cheek * 0.85);
        // A plain bridge, rusty between the eyes and grey brown over the nose.
        let bridge = smooth(44.0, 14.0, m.x + 2.0 * ragged) * smooth(-94.0, -64.0, m.y + 7.0 * some) * smooth(50.0, 62.0, m.z);
        let ash = smooth(-90.0, -55.0, m.y + 3.0 * some);
        let plain = vec3(0.430, 0.245, 0.110).lerp(vec3(0.190, 0.140, 0.098), ash);
        blend(&mut c, plain * (1.0 + 0.30 * fine), bridge * 0.85);

        // Pale over the eye.
        let brow = near(m, &[[52.0, -124.0, 158.0], [70.0, -138.0, 160.0]]);
        blend(&mut c, WHITE, smooth(17.0, 2.0, brow + 2.2 * ragged) * 0.55);

        // Spots: small and close on the forehead, larger down the cheeks, and
        // none on the bridge, the pads or round the eyes.
        let eyes = near(m, &[[46.0, -112.0, 122.0], [62.0, -132.0, 136.0], [84.0, -156.0, 140.0]]);
        let pad = near(m, &[[30.0, 4.0, 8.0], [60.0, -20.0, 10.0], [70.0, -50.0, 0.0]]);
        let free = smooth(20.0, 25.0, eyes) * smooth(24.0, 31.0, pad) * (1.0 - smooth(0.2, 0.7, bridge)) * smooth(28.0, 44.0, m.x + 200.0 * smooth(-82.0, -94.0, m.y)) * smooth(4.0, 10.0, brow);
        // Laid out on the skin itself, seen from the middle of the skull, so
        // that every one keeps its size.
        let out = vec3(own.x * p.q.x.signum(), own.y + 150.0, own.z - 45.0);
        let far = out.length();
        let out = out.normalize_or_zero();
        let round = (94.0 + 0.45 * (far - 94.0)) * out.y.clamp(-1.0, 1.0).acos();
        let turn = out.x.atan2(out.z);
        let wide = 7.6 + 4.2 * smooth(0.7, 1.9, turn.abs()) + 2.5 * smooth(110.0, 170.0, round);
        let flat = vec2(turn.sin(), turn.cos()) * round;
        let flat = flat + 1.6 * vec2(noise(own / 11.0, self.seed + 21), noise(own / 11.0, self.seed + 22));
        let spot = smooth(0.06, -0.04, spots(flat / wide, self.seed + 3) + 0.05 * p.w + 0.05 * fine);
        blend(&mut c, BLACK * 1.3, spot * free * 0.96);

        // The upright stroke at the inner end of the brow.
        let stroke = near(m, &[[43.0, -122.0, 150.0], [45.0, -130.0, 172.0], [41.0, -138.0, 184.0]]);
        blend(&mut c, BLACK * 1.3, smooth(4.6, 1.8, stroke + 1.3 * ragged) * 0.92);
        // White under the eye, and a thin black line under that.
        let under = near(m, &[[47.0, -110.0, 109.0], [61.0, -124.0, 112.5], [76.0, -140.0, 121.0], [90.0, -156.0, 132.0]]);
        blend(&mut c, WHITE, smooth(17.0, 11.0, under + 0.5 * ragged) * 0.92);
        blend(&mut c, WHITE, crate::lion_coat::under_eye(own + 4.0 * Vec3::NEG_X, mask::LEOPARD, 0.42, 0.010 * ragged) * 0.92);
        let line = near(m, &[[53.0, -112.0, 98.0], [70.0, -128.0, 104.0], [86.0, -146.0, 116.0]]);
        blend(&mut c, BLACK * 1.6, smooth(3.4, 1.2, line + 0.7 * ragged) * smooth(-0.35, 0.05, some + 0.4 * fine) * 0.85);
        // The dark line from the corner of the eye down beside the nose.
        let tear = near(vec3(m.x, 0.0, m.z), &[[42.0, 0.0, 116.0], [37.5, 0.0, 100.0], [38.5, 0.0, 84.0], [42.0, 0.0, 66.0]]);
        blend(&mut c, BLACK * 1.6, smooth(4.5 + 5.0 * smooth(84.0, 110.0, m.z), 1.0, tear + 1.4 * ragged) * smooth(90.0, 112.0, m.z) * smooth(-135.0, -120.0, m.y) * 0.85);

        // White pads with rows of black strokes that rise to the cheek.
        let pads = smooth(-80.0, -55.0, m.y) * smooth(50.0, 34.0, m.z);
        blend(&mut c, WHITE * 1.05, pads * smooth(44.0, 26.0, m.z + 0.30 * m.x + ragged) * 0.92);
        let row = (m.z - 13.0 - 0.28 * (m.x - 40.0)) / 10.5 + 0.10 * some;
        let step = (m.x - 0.55 * m.y) / 13.0 + 0.5 * row.round();
        let dash = ((row - row.round()) * 1.15).hypot(0.40 * (step - step.round()));
        let rows = smooth(20.0, 27.0, m.x) * smooth(92.0, 78.0, m.x - 0.25 * m.y) * smooth(2.4, 1.7, row.abs());
        blend(&mut c, BLACK * 1.3, smooth(0.30, 0.20, dash + 0.05 * p.w) * rows * smooth(-86.0, -62.0, m.y) * 0.95);

        // White below, with black at the corner of the mouth.
        let chin = smooth(14.0, 0.0, m.x - 38.0 - 0.45 * (m.z + 20.0).min(0.0)) * smooth(-70.0, -46.0, m.y) * smooth(0.0, -9.0, m.z + 0.0035 * m.x * m.x);
        blend(&mut c, WHITE * 1.12, chin.max(smooth(-14.0, -30.0, m.z + ragged) * 0.8));
        let dust = smooth(24.0, 6.0, m.x) * smooth(-34.0, -12.0, m.z) * chin;
        blend(&mut c, BLACK * 2.0, dust * smooth(-0.1, 0.5, fine) * 0.60);
        let low = m.z + crate::lion_coat::droop(crate::cat_coat::Cat::Leopard, m.x);
        let corner = near(vec3(m.x, 0.0, low), &[[52.0, 0.0, -20.0], [64.0, 0.0, -18.0], [76.0, 0.0, -12.0]]) + 20.0 * smooth(-96.0, -112.0, m.y);
        blend(&mut c, BLACK * 1.2, smooth(9.0, 3.0, corner + 1.8 * ragged) * 0.88);
        hair += chin * (2.0 + 7.0 * smooth(-20.0, -44.0, m.z));

        let hung = crate::lion_coat::droop(crate::cat_coat::Cat::Leopard, m.x);
        // Black down to the floor of the slit as well.
        let line = [[0.0, 12.0, -5.0], [26.0, 9.0, -8.5], [46.0, -6.0, -15.0], [62.0, -40.0, -21.5], [59.0, -80.0, -28.0]];
        let at = m + Vec3::Z * hung;
        let deep = near(at + Vec3::Y * 6.0, &line).min(near(at + Vec3::Y * 11.0, &line) + 1.0);
        let lips = near(at, &line).min(deep + 9.0 * smooth(44.0, 50.0, m.x)) + 9.0 * smooth(52.0, 58.0, m.x);
        let lips = smooth(5.2, 3.0, lips + 0.5 * p.w + 0.08 * (m.x - 48.0).max(0.0));
        blend(&mut c, BLACK, lips);
        hair *= 1.0 - 0.9 * smooth(0.55, 1.0, lips);
        blend(&mut c, BLACK * 1.8, smooth(-1.6, -0.2, nose) * 0.90);
        let groove = smooth(6.4, 4.2, m.x + 0.4 * p.w.abs() + 0.10 * (16.0 - m.z).max(0.0)) * smooth(-6.0, -3.0, m.z) * smooth(34.0, 28.0, m.z) * smooth(-22.0, -12.0, m.y);
        blend(&mut c, BLACK, groove);
        hair *= 1.0 - 0.8 * groove;
        Spot {
            colour: c * (1.0 - crate::lion_coat::under_jaw(m)),
            hair: hair * 0.001 / 0.95,
            rough: 0.62 + 0.38 * groove.max(lips).max(smooth(-9.0, -3.0, nose)),
        }
    }
}
