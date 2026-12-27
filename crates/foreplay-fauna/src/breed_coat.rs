//! The coat of dogs: hair as long as the breed's, in its colours.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::dog::{Dark, Look};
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
        // On a short face it is broad and round, and lies back.
        let bare = if look.folds.is_some() {
            let round = vec2(x / (half * 0.98), (m.y - 28.5) / 20.0).length();
            (14.0 * (1.0 - round))
                .max((2.2 - x).min(m.y + 4.0).min(27.0 - m.y))
                .min(m.z + 26.0)
        } else {
            bare
        };
        if p.on == bone::HEAD && bare > 0.0 && m.y < top + 8.0 {
            return Spot {
                colour: look.bare
                    * (1.0 + 1.5 * p.mottle)
                    * if look.folds.is_some() { 0.45 } else { 1.0 },
                hair: 0.0,
                rough: if look.folds.is_some() { 0.44 } else { 0.30 },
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
            let short = if self.lean { 0.30 } else { 0.55 };
            hair *= short + (1.0 - short) * smooth(0.52, 1.09, p.q.y / look.elbow);
        }
        if let Some((Dark::Points, black)) = look.dark {
            // Black, with tan feet, a tan patch on each side of the breast and
            // tan under the tail.
            let y = p.q.y / look.elbow + 0.10 * p.w;
            let foot = if p.on >= bone::LEGS {
                smooth(0.72, 0.50, y - 0.20 * smooth(0.0, 0.7, p.inside))
            } else {
                0.0
            };
            let patch = vec2((p.q.x.abs() - 0.055) / 0.040, (y - 1.22) / 0.20).length();
            let breast = smooth(1.15, 0.6, patch) * smooth(0.10, 0.20, p.q.z);
            let tail = if p.on == bone::TAIL {
                smooth(-0.35, -0.75, up)
            } else {
                0.0
            };
            if p.on != bone::HEAD {
                blend(&mut c, black, 1.0 - foot.max(breast).max(tail));
            }
        } else if let Some((Dark::Pied, patch)) = look.dark {
            let spot = noise(p.q * vec3(3.0, 5.0, 4.2), self.seed + 41);
            let side = noise(vec3(p.q.x * 6.0, 3.0, p.q.z * 3.1), self.seed + 57);
            let on = smooth(
                0.02,
                0.10,
                spot + 0.5 * side + 0.35 * up - 0.12 + 0.05 * p.w,
            );
            if p.on != bone::HEAD && p.on < bone::LEGS {
                blend(&mut c, patch, on * 0.95);
            }
        } else if let Some((Dark::Brindle, dark)) = look.dark {
            // Uneven stripes, leaning back as they come down, that break off
            // and fade towards the belly, the feet and the head.
            let at = p.q.z + 0.07 * p.q.y;
            let bend = noise(vec3(p.q.x * 5.0, p.q.y * 6.0, p.q.z * 9.0), self.seed + 61);
            let wave = (std::f32::consts::TAU * (at / 0.029 + 2.0 * bend)).sin();
            let whole = noise(p.q * vec3(13.0, 13.0, 34.0), self.seed + 67);
            let on = smooth(0.15, 0.85, wave + 0.35 * p.w) * smooth(-0.25, 0.45, whole);
            let low = if p.on >= bone::LEGS { smooth(0.20, 0.45, p.q.y) } else { 1.0 };
            if p.on != bone::HEAD {
                blend(&mut c, dark, 0.55 * on * low * smooth(-0.75, -0.05, up));
            }
        } else if let Some((what, black)) = look.dark {
            if p.on == bone::TAIL {
                blend(&mut c, black, smooth(-0.75, -0.10, up + p.w * 0.5) * 0.92);
            } else if p.on != bone::HEAD {
                // It hangs over the back like a blanket, lowest behind the
                // shoulders, and runs up the neck.
                let deep = if what == Dark::Mask { 0.090 } else { 0.075 };
                let low = 0.50 - deep
                    + 0.07 * smooth(0.05, -0.30, p.q.z)
                    + 0.10 * smooth(0.18, 0.34, p.q.z);
                let edge = smooth(low, low + 0.075, p.q.y + 0.030 * p.w);
                // Darkest along the back; on the sides grey hairs stand among
                // the black ones, and on a shepherd's neck tan ones.
                let hairs = 0.5 + 0.5 * noise(p.q * vec3(70.0, 45.0, 14.0), self.seed + 23);
                let neck = f32::from(u8::from(matches!(p.on, bone::NECK | bone::NAPE)));
                let (among, share) = if what == Dark::Mask {
                    (vec3(0.27, 0.262, 0.250), 0.85 * smooth(0.690, 0.600, p.q.y).max(0.6 * neck))
                } else {
                    (look.back.lerp(vec3(0.20, 0.175, 0.145), 0.4), (0.70 * neck).max(0.25 * smooth(0.66, 0.56, p.q.y)))
                };
                let black = black.lerp(among, share * (0.35 + 0.65 * hairs));
                // A pale bar comes down behind the shoulder.
                let bar = (-((p.q.z - 0.095 + 0.30 * (p.q.y - 0.60) + 0.035 * p.w + 0.012 * noise(p.q * vec3(9.0, 14.0, 9.0), self.seed + 31)) / 0.030).powi(2)).exp() * smooth(0.690, 0.600, p.q.y);
                let black = black.lerp(pale, 0.55 * bar * (1.0 - neck));
                blend(
                    &mut c,
                    black,
                    edge * smooth(0.75, 0.10, p.under)
                        .max(smooth(0.52, 0.58, p.q.y) * smooth(0.02, -0.10, p.q.z))
                        * 0.96,
                );
            }
        }
        if p.on == bone::TAIL {
            // A brush on the dogs with wool under their coat.
            // It starts short, or it stands up as a tuft over the rump.
            let along = smooth(0.05, 0.20, p.q.distance(vec3(0.0, 0.625, -0.425)));
            hair *= if self.lean { 0.60 + 1.40 * along } else { 1.25 };
        } else if self.lean && p.on == bone::PELVIS {
            hair *= 0.70 + 0.30 * smooth(0.06, 0.18, p.q.distance(vec3(0.0, 0.625, -0.425)));
        } else if self.lean && matches!(p.on, bone::NECK | bone::NAPE) {
            hair *= 1.30;
        }
        if p.on == bone::HEAD {
            let d = m - look.eye;
            let away = d.length();
            // Short on the face, shortest on the muzzle.
            let back = smooth(look.eye.z + 10.0, look.eye.z - 75.0, m.z);
            let crown = smooth(look.eye.z - 12.0, look.eye.z - 105.0, m.z);
            let face = (0.0062f32).min(look.long * 0.8);
            hair = face * (0.62 + 0.38 * back) + (look.long * 0.85 - face).max(0.0) * crown;
            // A thick coat stands off the cheeks as a ruff.
            let ruff = smooth(0.030, 0.046, look.long)
                * smooth(look.eye.x + 6.0, look.eye.x + 24.0, m.x)
                * smooth(look.eye.z + 4.0, look.eye.z - 34.0, m.z)
                * smooth(look.eye.y + 12.0, look.eye.y - 12.0, m.y);
            hair += 0.011 * ruff;
            hair *= 0.35 + 0.65 * smooth(13.0, 26.0, away);
            // On a wrinkled face it is so short that every fold shows.
            if look.folds.is_some() {
                hair *= 0.55;
            }
            // Pale over the eyes and on the cheeks and lips, deeper along the
            // middle of the forehead and on the bridge.
            let side = smooth(10.0, 40.0, m.x);
            blend(
                &mut c,
                pale,
                (0.45 + 0.35 * side)
                    * if look.dark.is_some_and(|d| d.0 == Dark::Saddle) {
                        0.6
                    } else {
                        1.0
                    }
                    * (1.0 - 0.8 * smooth(0.45, 1.0, back)),
            );
            let brow = vec2(
                (m.x - look.eye.x + 6.0) / 17.0,
                (m.y - look.eye.y - 19.0) / 9.0,
            );
            blend(
                &mut c,
                pale * 1.05,
                smooth(1.4, 0.4, brow.length()) * if look.dark.is_some() { 0.25 } else { 0.6 },
            );
            if let Some((Dark::Points, black)) = look.dark {
                // Tan along the sides of the muzzle up to a line that falls
                // from the top of the nose to the corner of the mouth, tan
                // under the jaw, and a spot over each eye.
                let tan = c;
                let t = (m.z / look.eye.z).clamp(0.0, 1.6);
                let line = 27.0 - 19.0 * t - 10.0 * (t - 1.0).max(0.0) + 4.0 * p.w;
                let muzzle = smooth(line + 5.0, line - 5.0, m.y)
                    * smooth(look.eye.z - 46.0, look.eye.z - 30.0, m.z + 6.0 * p.w);
                let spot = vec2(
                    (m.x - look.eye.x + 9.0) / 7.0,
                    (m.y - look.eye.y - 17.5) / 5.6,
                );
                let spot = smooth(1.15, 0.65, spot.length() + 0.25 * p.w);
                blend(&mut c, black, 1.0);
                blend(&mut c, tan, (muzzle * 0.94).max(spot * 0.85));
            }
            if let Some((Dark::Pied, patch)) = look.dark {
                // A patch over each eye and ear, white between and below them.
                let short = if look.folds.is_some() { 1.0 } else { 0.0 };
                let from = 13.0 + 11.0 * short;
                let out = smooth(
                    from,
                    from + 10.0,
                    m.x + 5.0 * p.w + 0.10 * (m.y - look.eye.y),
                );
                let low = look.eye.y - 34.0 + 14.0 * short;
                let low = smooth(low, low + 12.0, m.y + 5.0 * p.w);
                let behind = smooth(look.eye.z + 15.0, look.eye.z + 4.0, m.z);
                blend(&mut c, patch, out * low * behind * 0.95);
                if look.folds.is_some() {
                    // Black round the nose and on the lips, thinning out to
                    // single hairs, and round the eyes, most below them.
                    let black = vec3(0.020, 0.018, 0.018);
                    let far = vec2(m.x * 0.90, m.y - 12.0).length() + 9.0 * p.w + 6.0 * fleck;
                    let ahead = smooth(look.eye.z + 11.0, look.eye.z + 19.0, m.z);
                    blend(&mut c, black, smooth(46.0, 27.0, far) * ahead * 0.93);
                    let under = vec2(
                        (m.x - look.eye.x + 1.0) / 19.0,
                        (m.y - look.eye.y + 7.0) / 17.0,
                    );
                    let near = smooth(1.15, 0.65, under.length() + 0.25 * p.w + 0.12 * fleck);
                    blend(&mut c, black, near * behind.max(0.8) * 0.90);
                }
            }
            if let Some((Dark::Mask, black)) = look.dark {
                // A dark cap comes down over the temples to the corners of the
                // eyes and leaves a white blaze between the brows.
                let side = smooth(8.0, 30.0, m.x);
                let low = look.eye.y + 37.0
                    - 30.0 * side
                    - 24.0
                        * smooth(
                            look.eye.x + 2.0,
                            look.eye.x + 22.0,
                            m.x + 0.4 * (look.eye.z - m.z).max(0.0),
                        );
                blend(
                    &mut c,
                    black,
                    smooth(low, low + 9.0, m.y + 6.0 * p.w) * 0.96,
                );
                // A thin line up the middle of the blaze.
                let line = smooth(4.0, 1.0, m.x + 2.0 * p.w)
                    * smooth(look.eye.y + 8.0, look.eye.y + 24.0, m.y);
                blend(&mut c, black * 2.0, line * 0.6);
            }
            if let Some((Dark::Saddle, black)) = look.dark {
                // The mask: the muzzle back to the inner corners of the eyes,
                // round the eyes, and all of the forehead and the temples. The
                // cheeks stay tan.
                let tan = c;
                let muzzle = smooth(
                    look.eye.z - 2.0,
                    look.eye.z + 26.0,
                    m.z + 9.0 * p.w - 0.55 * (m.x - 14.0).max(0.0),
                );
                let low = look.eye.y - 7.0 + 0.10 * (look.eye.z - m.z).max(0.0);
                let high = smooth(low - 5.0, low + 7.0, m.y + 7.0 * p.w);
                let round = smooth(24.0, 13.0, away + 5.0 * p.w);
                // Between the eyes the two run together.
                let between = smooth(36.0, 20.0, m.x + 4.0 * p.w)
                    * smooth(look.eye.y - 30.0, look.eye.y - 18.0, m.y);
                let mask = muzzle.max(high).max(round).max(between);
                blend(&mut c, black * 1.3, mask * (0.93 + 0.05 * fleck));
                // A tan spot over the inner end of each eye, and tan hairs
                // among the black ones up the forehead.
                let spot = vec2(
                    (m.x - look.eye.x + 9.0 - 0.25 * (m.y - look.eye.y - 18.0)) / 8.0,
                    (m.y - look.eye.y - 19.0) / 6.5,
                );
                blend(
                    &mut c,
                    tan,
                    smooth(1.35, 0.35, spot.length() + 0.45 * p.w) * 0.45,
                );
                let streak = smooth(17.0, 7.0, (m.x - 14.0).abs() + 5.0 * p.w)
                    * smooth(look.eye.y + 12.0, look.eye.y + 30.0, m.y)
                    * smooth(0.75, 0.25, back);
                blend(&mut c, tan, streak * 0.50);
                // Greyer along the bridge, where the hair is thinnest.
                let bridge = smooth(15.0, 5.0, m.x + 4.0 * p.w) * muzzle;
                blend(&mut c, vec3(0.050, 0.043, 0.040), bridge * 0.5);
            }
            if look.folds.is_some() {
                // Bare, darker skin shows where the face folds.
                let (away, deep) = look.crease(m);
                let deep = smooth(6.0, 1.5, away + 1.5 * p.w) * smooth(2.0, 8.0, deep);
                blend(&mut c, vec3(0.110, 0.055, 0.042), deep * 0.62);
                hair *= 1.0 - 0.45 * deep;
                // Never bare: the smooth coat runs up to the lids.
                hair = hair.max(0.0021);
            }
            // Dark skin shows through round the eyes, most at the inner corner.
            let out = if d.x > 0.0 { 1.35 } else { 0.95 };
            let ring = vec2(
                d.x * out,
                if d.y > -4.0 {
                    (d.y + 4.0) * 1.7
                } else {
                    d.y + 4.0
                },
            )
            .length()
            .max(0.35 * d.z.abs());
            blend(
                &mut c,
                look.bare * if look.dark.is_some() { 1.2 } else { 2.0 },
                smooth(18.0, 10.0, ring + 4.0 * p.w)
                    * if look.dark.is_some() { 0.85 } else { 0.68 },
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
                smooth(40.0, 25.0, nose + 8.0 * p.w)
                    * if look.folds.is_some() { 0.0 } else { 0.45 },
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
            let shade = match look.dark {
                Some((Dark::Saddle | Dark::Points, _)) => 0.45,
                Some((Dark::Mask | Dark::Pied, _)) => 0.8,
                Some((Dark::Brindle, _)) | None => 1.0,
            };
            let skin = (vec3(0.42, 0.235, 0.175) * shade)
                .lerp(look.bare, smooth(0.25, 0.04, look.back.max_element()));
            // Long soft hair grows out of the root and off the front edge.
            let tuft = smooth(0.62, 0.05, up + 0.30 * (1.0 - across))
                .max(smooth(0.25, 0.95, across) * smooth(0.95, 0.45, up));
            let short = if look.dark.is_some() { 0.012 } else { 0.0 };
            (
                skin.lerp(
                    look.pale * shade.max(0.7),
                    match look.dark {
                        Some((Dark::Mask, _)) => 0.45 + 0.5 * rim.max(tuft),
                        _ => 0.30 + 0.45 * rim.max(tuft) * shade,
                    },
                ),
                0.0014 + short * tuft,
            )
        } else {
            let root = if look.dark.is_some() { 0.0 } else { 0.35 };
            let own = match look.dark {
                Some((Dark::Pied, patch)) => patch * 0.8,
                _ => look.ears,
            };
            let c = own.lerp(look.back, root * smooth(0.35, 0.0, up));
            (c, look.long.min(0.011) * 0.62)
        };
        Spot {
            colour: c * (1.0 - 0.18 * rim),
            hair: hair * self.size,
            rough: 0.60,
        }
    }
}
