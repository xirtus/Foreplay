//! The plains zebra: our horse, smaller, with a heavier head on a shorter
//! neck, round ears, a mane that stands up and stripes.

use crate::coat::{Skin, Spot, noise, smooth};
use crate::horse_coat::Paint;
use crate::plan::{Bone, Lock, Plan, bone, dice};
use bevy_math::{Vec3, vec3};

const BLACK: Vec3 = vec3(0.017, 0.013, 0.011);
const WHITE: Vec3 = vec3(0.640, 0.570, 0.470);

impl Plan {
    /// A plains zebra, about 1.3 m at the withers.
    pub fn zebra(seed: u64) -> Self {
        use bone::*;
        let mut p = Self::horse_in(seed, Paint::STRIPES);
        // As the horse is drawn.
        let k = p.skin.size;
        p.scale(1.0 / k);

        // Where the horse has its head, and where a zebra carries its bigger one.
        let (base, poll) = (p.bones[NECK].head, p.bones[HEAD].head);
        let to = poll + vec3(0.0, -0.105, -0.085);
        let long = (poll - base).length_squared();
        let up_neck = |q: Vec3| ((q - base).dot(poll - base) / long).clamp(0.0, 1.0);
        const BIG: f32 = 1.10;
        let ears = [EAR_L, EAR_R];
        let place = |on: usize, q: Vec3| -> Vec3 {
            if on == HEAD || ears.contains(&on) {
                return to + (q - poll) * BIG;
            }
            // Shorter legs under a deeper barrel.
            let q = vec3(q.x, q.y - 0.055 * smooth(0.30, 1.05, q.y), q.z * 0.97);
            q + (to - poll) * up_neck(q) * f32::from(u8::from(q.z > 0.3 && q.y > 1.0))
        };
        let grown = |on: usize| {
            if on == HEAD || ears.contains(&on) {
                BIG
            } else {
                1.0
            }
        };
        for f in p.flesh.iter_mut().chain(&mut p.hollows) {
            (f.a, f.b) = (place(f.bone, f.a), place(f.bone, f.b));
            let k = match f.bone {
                CHEST | LOIN | PELVIS => 1.03,
                NECK | NAPE => 1.07,
                on => grown(on),
            };
            f.ra *= k;
            f.rb *= k;
            f.soft *= k;
        }
        for (i, b) in p.bones.iter_mut().enumerate() {
            // The neck's last bone ends where the head begins.
            (b.head, b.tail) = (
                place(i, b.head),
                if i == NAPE { to } else { place(i, b.tail) },
            );
        }
        for id in ears {
            // Longer and rounder, and a little further apart.
            let side = p.bones[id].head.x.signum();
            let b = &mut p.bones[id];
            b.tail = b.head + (b.tail - b.head) * 1.02 + vec3(0.022 * side, 0.0, 0.0);
        }
        p.ear = [0.215, 2.75];
        for e in &mut p.eyes {
            *e = place(HEAD, *e);
        }
        p.eye_radius *= 1.04;
        p.mouth = place(HEAD, p.mouth);
        p.whiskers.0 = place(HEAD, p.whiskers.0);
        p.hip = place(PELVIS, vec3(0.0, p.hip, -0.6)).y;

        // The mane stands along the whole crest and ends in a tuft between the
        // ears.
        let own = |k: u64| dice(seed + 5, k);
        let tail: Vec<Lock> = p.locks.iter().filter(|l| l.bone == TAIL).copied().collect();
        p.locks.clear();
        let crest = [
            (HEAD, vec3(0.0, 1.905, 1.110)),
            (NAPE, vec3(0.0, 1.888, 1.030)),
            (NAPE, vec3(0.0, 1.765, 0.800)),
            (NECK, vec3(0.0, 1.640, 0.650)),
            (NECK, vec3(0.0, 1.500, 0.430)),
        ];
        let count = 2600;
        for i in 0..count {
            let u = (i as f32 + own(100 + i)) / count as f32 * 4.0;
            let k = (u as usize).min(3);
            let on = crest[k].0;
            let root =
                place(on, crest[k].1).lerp(place(crest[k + 1].0, crest[k + 1].1), u - k as f32);
            let along = (crest[k].1 - crest[k + 1].1).normalize();
            let up = vec3(0.0, along.z, -along.y);
            let across = own(15_100 + i) - 0.5;
            p.locks.push(Lock {
                bone: on,
                root: root + vec3(0.030 * across, 0.0, 0.0) - up * 0.018,
                way: up + vec3(0.30 * across, 0.0, 0.0) + along * (0.25 * (own(26_100 + i) - 0.4)),
                long: (0.138 + 0.034 * own(37_100 + i))
                    * (1.0 - 0.65 * smooth(3.2, 4.0, u))
                    * (0.8 + 0.2 * smooth(0.0, 0.6, u))
                    + 0.018,
                wide: 0.006,
            });
        }
        // Only the lower half of the tail has long hair.
        let (from, end) = (p.bones[TAIL].head, p.bones[TAIL].tail);
        for (i, mut l) in tail.into_iter().enumerate() {
            let d = 0.45 + 0.55 * own(48_100 + i as u64);
            l.root = from.lerp(end, d) + (l.root - vec3(0.0, l.root.y, l.root.z)) * 0.8;
            l.long = 0.42 + 0.16 * own(49_500 + i as u64);
            l.wide = 0.013;
            p.locks.push(l);
        }
        p.sight = foreplay_eyes::AnimalEye::Zebra;
        p.name = "zebra";
        p.mass *= 0.98;
        p.scale(0.86 * (0.97 + 0.06 * dice(seed, 3)));
        p
    }
}

/// Black where the wave is up; `wide` is the black's share of it.
fn band(wave: f32, wide: f32) -> f32 {
    let off = (wave - wave.round()).abs();
    smooth(0.5 * wide + 0.045, 0.5 * wide - 0.045, off)
}

impl Skin {
    /// The stripes run as lines of one wave over the whole animal.
    pub(crate) fn zebra_at(&self, q: Vec3, n: Vec3, on: usize, bones: &[Bone]) -> Spot {
        let w = noise(q * 9.0, self.seed + 1);
        let fine = noise(q * 24.0, self.seed + 2);
        let mottle = noise(q * 30.0, self.seed) * 0.06;
        let mut hair = 0.0065;
        let black;
        let mut c = WHITE;
        if on == bone::HEAD {
            let axis = bones[bone::HEAD];
            let along = (axis.tail - axis.head).normalize_or_zero();
            let brow = vec3(0.0, along.z, -along.y);
            // In the lengths of the horse's head.
            let from = (q - axis.head / self.size) / 1.10;
            let (t, u, x) = (from.dot(along), from.dot(brow), from.x.abs());
            // Narrow lines down the forehead run together over the nose; the
            // cheek has broad arcs round the corner of the mouth.
            // They bow out round the forehead and close again at its top.
            let half = 0.030 + 0.052 * (-((t - 0.170) / 0.135).powi(2)).exp();
            let lines = band(x / half * 3.4 + 0.18 * w + 0.5, 0.50);
            let r = ((t - 0.500).powi(2) + 1.35 * (u + 0.030).powi(2)).sqrt();
            let arcs = band((r + 0.010 * w + 0.004 * fine) / 0.040, 0.52);
            let top = smooth(0.008, 0.024, u + 0.003 * w);
            black = arcs + (lines - arcs) * top;
            c = c.lerp(BLACK, black);
            // The dark muzzle, with a rusty edge.
            let nose = t - 0.05 * u + 0.012 * w;
            let rust = smooth(0.335, 0.395, nose)
                .max(0.8 * smooth(0.290, 0.350, nose) * smooth(0.040, 0.010, x) * top);
            c = c.lerp(vec3(0.170, 0.066, 0.028), rust * (0.55 + 0.45 * black));
            let velvet = smooth(0.385, 0.430, nose);
            c = c.lerp(vec3(0.026, 0.021, 0.020) * (1.0 + 4.0 * mottle), velvet);
            hair *= 1.0 - 0.72 * velvet;
            let eye = vec3(x, t, u) - vec3(0.0935, 0.178, 0.018);
            c = c.lerp(
                BLACK * 1.3,
                smooth(0.040, 0.029, eye.length() + 0.004 * fine),
            );
            return Spot {
                colour: c * (1.0 + mottle),
                hair: hair * self.size,
                rough: 0.62,
            };
        }
        // The flank's stripes stand; behind it they fan round this point and
        // come down on the hind legs as rings.
        let hub = vec3(0.0, 0.80, -0.20);
        const STEP: f32 = 0.104;
        const RING: f32 = 0.050;
        let d = q - hub;
        let hind = d.z < 0.0 || on >= bone::LEGS && q.z < -0.15;
        let wave = if on == bone::TAIL {
            q.y / 0.035
        } else if hind {
            let angle = if d.y < 0.0 {
                std::f32::consts::FRAC_PI_2
            } else {
                (-d.z).max(0.0).atan2(d.y)
            };
            let turn = angle * 0.40 / STEP * smooth(0.0, 0.34, d.z.hypot(d.y));
            let down = (-d.y).max(0.0);
            -turn - 9.0 * down - 13.0 * down * down
        } else {
            // Up the neck they stand across it.
            let neck = q - vec3(0.0, 1.22, 0.46);
            let high = neck.dot(vec3(0.0, 0.74, 0.67)).max(0.0);
            let body = d.z.min(0.72 + 0.35 * (q.y - 1.2).clamp(-0.4, 0.3));
            let leg = if on >= bone::LEGS {
                (0.98 - q.y).max(0.0)
            } else {
                0.0
            };
            let flat = smooth(0.0, 0.20, leg);
            (body * (1.0 - 0.75 * flat)) / STEP + 0.92 * high / STEP + leg / RING
        };
        let leg = on >= bone::LEGS && q.y < 0.90;
        let warp = if leg {
            0.16 * w + 0.10 * fine
        } else {
            0.20 * w + 0.06 * fine
        };
        let low = smooth(0.92, 0.80, q.y) * f32::from(u8::from(!leg));
        let wide = if leg { 0.50 } else { 0.58 - 0.38 * low };
        // Now and then a stripe forks: a thin white line in a broad one.
        let own = noise(vec3((wave + warp).round() * 5.1, 0.5, 0.5), self.seed + 4);
        let mut on_it = band(wave + warp, wide * (1.0 + 0.22 * own));
        if !leg && own > 0.05 {
            let open = smooth(1.02, 0.92, q.y + 0.10 * w);
            on_it *= 1.0 - open * band(wave + warp, 0.16);
        }
        // Pale inside the legs and under the belly, dark along the spine.
        let inside = if on >= bone::LEGS {
            smooth(0.2, 0.8, -n.x * q.x.signum())
        } else {
            0.0
        };
        black = (on_it * (1.0 - 0.55 * inside)).max(
            smooth(0.022, 0.012, q.x.abs())
                * smooth(0.7, 0.95, n.y)
                * f32::from(u8::from(on <= bone::CHEST)),
        );
        c = c.lerp(BLACK, black);
        if on >= bone::LEGS {
            let slant = q.y - 0.10 + (if q.z > -0.1 { q.z - 0.519 } else { q.z + 0.739 }) * -0.16;
            c = c.lerp(BLACK * 1.4, smooth(0.075, 0.030, slant));
            if slant < 0.0 {
                let ring = 1.0 + 0.16 * noise(vec3(q.x * 9.0, q.y * 190.0, q.z * 9.0), self.seed);
                return Spot {
                    colour: vec3(0.052, 0.046, 0.042) * ring,
                    hair: 0.0,
                    rough: 0.42,
                };
            }
        }
        Spot {
            colour: c * (1.0 + mottle),
            hair: hair * self.size,
            rough: 0.62,
        }
    }

    /// White behind with a black tip and a black band, grey fur inside.
    pub(crate) fn zebra_ear(&self, across: f32, up: f32, inside: bool) -> Spot {
        let edge = smooth(0.78, 0.96, across.abs());
        let c = if inside {
            vec3(0.440, 0.390, 0.330).lerp(BLACK * 3.0, edge.max(smooth(0.90, 1.0, up)) * 0.7)
        } else {
            let dark = smooth(0.74, 0.80, up).max(smooth(0.16, 0.22, up) * smooth(0.42, 0.36, up));
            WHITE.lerp(BLACK * 1.3, dark)
        };
        Spot {
            colour: c,
            hair: if inside { 0.017 } else { 0.004 } * self.size,
            rough: 0.62,
        }
    }
}
