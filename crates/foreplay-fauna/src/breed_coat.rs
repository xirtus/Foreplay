//! The coat of dogs: hair as long as the breed's, in its colours.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::dog::Look;
use crate::plan::bone;
use crate::wild_coat::{Place, blend};
use bevy_math::{vec2, vec3};

impl Skin {
    pub(crate) fn dog_at(&self, p: &Place, look: &Look) -> Spot {
        let m = look.skull.mm(p.q);
        let m = vec3(m.x.abs(), m.y, m.z);
        // The nose pad: round above, narrower below, drawn into the cleft.
        let [half, top, low] = look.nose;
        let x = m.x + p.w * 0.5;
        let wide = half * (0.62 + 0.38 * smooth(low + 2.0, low + 13.0, m.y));
        let front = m.z + 21.0 - 7.0 * (x / half).powi(2);
        let bare = (wide - x)
            .min(front)
            .min(m.y - low + 9.0 * smooth(3.0, 1.0, x));
        if p.on == bone::HEAD && bare > 0.0 && m.y < top + 8.0 {
            return Spot {
                colour: look.bare * (1.0 + 1.5 * p.mottle),
                hair: 0.0,
                rough: 0.30,
            };
        }
        let fleck = noise(p.q * vec3(150.0, 150.0, 90.0), self.seed + 5);
        let mut c = look.back * (1.0 + p.mottle + 0.07 * fleck);
        let pale = look.pale * (1.0 + 0.6 * p.mottle + 0.05 * fleck);
        let mut hair = look.long;
        let up = p.top;
        if p.on != bone::HEAD {
            // Paler below: breast, belly, backs of the thighs, under the tail.
            let below = smooth(0.35, -0.55, up + p.w * 0.25);
            blend(&mut c, pale, below * 0.75);
            blend(&mut c, pale, smooth(-0.30, 0.55, p.under) * 0.45);
        }
        if p.on >= bone::LEGS {
            blend(
                &mut c,
                pale,
                (0.35 + 0.45 * smooth(0.0, 0.7, p.inside)) * smooth(0.60, 0.42, p.q.y),
            );
            hair *= 0.55 + 0.45 * smooth(0.22, 0.46, p.q.y);
        }
        if let Some(black) = look.saddle {
            if p.on == bone::TAIL {
                blend(&mut c, black, smooth(-0.75, -0.10, up + p.w * 0.5) * 0.92);
            } else if p.on != bone::HEAD {
                // It hangs over the back like a blanket, lowest behind the
                // shoulders, and runs up the neck.
                let low =
                    0.50 + 0.07 * smooth(0.05, -0.30, p.q.z) + 0.10 * smooth(0.18, 0.34, p.q.z);
                let edge = smooth(low, low + 0.075, p.q.y + 0.030 * p.w);
                blend(&mut c, black, edge * smooth(0.75, 0.10, p.under) * 0.96);
            }
        }
        if p.on == bone::TAIL {
            hair *= 1.25;
        }
        if p.on == bone::HEAD {
            let d = m - look.eye;
            let away = d.length();
            // Short on the face, shortest on the muzzle.
            let back = smooth(look.eye.z + 10.0, look.eye.z - 75.0, m.z);
            let face = (0.0062f32).min(look.long * 0.8);
            hair = face * (0.62 + 0.38 * back) + (look.long * 0.85 - face).max(0.0) * back;
            hair *= 0.35 + 0.65 * smooth(13.0, 26.0, away);
            // Pale over the eyes and on the cheeks and lips, deeper along the
            // middle of the forehead and on the bridge.
            let side = smooth(10.0, 40.0, m.x);
            blend(
                &mut c,
                pale,
                (0.45 + 0.35 * side) * (1.0 - 0.8 * smooth(0.45, 1.0, back)),
            );
            let brow = vec2(
                (m.x - look.eye.x + 6.0) / 17.0,
                (m.y - look.eye.y - 19.0) / 9.0,
            );
            blend(
                &mut c,
                pale * 1.05,
                smooth(1.4, 0.4, brow.length()) * if look.saddle.is_some() { 0.25 } else { 0.6 },
            );
            if let Some(black) = look.saddle {
                // The mask: the muzzle to under the eyes, a wedge up the
                // middle of the forehead, and the crown between the ears.
                let muzzle = smooth(
                    look.eye.z + 14.0,
                    look.eye.z + 48.0,
                    m.z + 9.0 * p.w - 0.35 * m.x,
                );
                blend(&mut c, black, muzzle * 0.94);
                let bridge = smooth(17.0, 6.0, m.x + 4.0 * p.w)
                    * smooth(look.eye.y - 34.0, look.eye.y - 10.0, m.y);
                blend(&mut c, black * 2.0, bridge * 0.72);
                let high = smooth(
                    look.eye.y + 15.0,
                    look.eye.y + 25.0,
                    m.y + 6.0 * p.w + 0.35 * (24.0 - m.x).max(0.0) * -1.0,
                );
                blend(&mut c, black * 1.4, high * 0.80);
                // Black lines from the corners of the eyes to the ears.
                let line = (d.y - 0.10 * (m.x - look.eye.x) + 1.0).abs();
                let out = smooth(6.0, 18.0, m.x - look.eye.x + 0.3 * (look.eye.z - m.z));
                blend(
                    &mut c,
                    black * 1.5,
                    smooth(13.0, 4.0, line + 5.0 * p.w) * out * 0.7,
                );
            }
            // Dark skin shows through round the eyes, most at the inner corner.
            let out = if d.x > 0.0 { 1.35 } else { 0.95 };
            let ring = vec2(d.x * out, if d.y > -4.0 { (d.y + 4.0) * 1.7 } else { d.y + 4.0 })
                .length()
                .max(0.35 * d.z.abs());
            blend(
                &mut c,
                look.bare * 2.0,
                smooth(18.0, 10.0, ring + 4.0 * p.w) * 0.68,
            );
            let tear = vec2(d.x + 12.0, d.y + 20.0).length();
            blend(
                &mut c,
                look.bare * 2.5,
                smooth(19.0, 4.0, tear + 3.0 * p.w) * 0.50,
            );
            // The rim of the nose is dark skin under the last short hairs.
            blend(&mut c, look.bare * 1.8, smooth(-5.0, -0.5, bare) * 0.92);
            // Dusky round the nose and on the lips and the chin.
            let nose = vec3(m.x, m.y - 24.0, m.z + 8.0).length();
            blend(
                &mut c,
                look.bare * 2.5,
                smooth(40.0, 25.0, nose + 8.0 * p.w) * 0.45,
            );
            let [z, y] = look.corner;
            let t = (m.z / z).clamp(0.0, 1.0);
            let line = -5.0 + (y + 5.0) * t.max(look.flews * 1.25 * smooth(2.0, 22.0, m.x));
            let near = (m.y - line + 3.0).abs();
            blend(
                &mut c,
                look.bare * 1.5,
                smooth(4.5, 1.0, near + 2.0 * p.w) * smooth(z, z * 0.4, m.z) * 0.45,
            );
            hair *= 0.45 + 0.55 * smooth(1.5, 7.0, near);
            // The short hair thins out over the edge of the nose.
            hair *= 0.30 + 0.70 * smooth(0.0, -6.0, bare);
            // Rows of whisker roots.
            let (row, along) = ((m.y - 2.0) / 7.0, (-m.z - 27.0) / 8.5);
            let along = along + 0.5 * row.round();
            let off = vec2((row - row.round()) * 7.0, (along - along.round()) * 8.5);
            if (0.0..=2.0).contains(&row.round()) && (0.0..=4.0).contains(&along.round()) {
                blend(
                    &mut c,
                    look.bare * 2.0,
                    smooth(1.9, 0.5, off.length()) * 0.35,
                );
            }
        }
        Spot {
            colour: c,
            hair,
            rough: 0.58,
        }
    }

    /// `across` is 1 at the edge near the middle of the head, -1 at the other.
    pub(crate) fn dog_ear(&self, look: &Look, across: f32, up: f32, inside: bool) -> Spot {
        let rim = smooth(0.86, 1.0, across.abs()).max(smooth(0.93, 1.0, up));
        let (c, hair) = if inside {
            // Darker in one whose ears are black outside.
            let shade = if look.saddle.is_some() { 0.45 } else { 1.0 };
            let skin = (vec3(0.42, 0.235, 0.175) * shade)
                .lerp(look.bare, smooth(0.25, 0.04, look.back.max_element()));
            (skin.lerp(look.pale, (0.35 + 0.4 * rim) * shade), 0.0012)
        } else {
            let c = look.ears.lerp(look.back, 0.35 * smooth(0.35, 0.0, up));
            (c, look.long.min(0.011) * 0.62)
        };
        Spot {
            colour: c * (1.0 - 0.18 * rim),
            hair: hair * self.size,
            rough: 0.60,
        }
    }
}
