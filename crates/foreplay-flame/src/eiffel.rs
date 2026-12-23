// SPDX-License-Identifier: MPL-2.0
//! A fire whirl comes down out of a storm cloud onto the Eiffel Tower.
//!
//! The tower gives way as a [`Frame`]: four corners a level, joined by chords, rings and crossed
//! braces that weigh and carry about what the real ones do. The finer lattice hangs in the cells
//! between the levels and goes along with them ([`iron`](crate::iron)).
//!
//! Two things are not nature. The iron heats [`HURRY`] times faster than it would, since a film
//! has seconds where a fire needs many minutes. And no cloud holds fuel.

use crate::flakes::Flake;
use crate::frame::Frame;
use crate::gas::Source;
use bevy_math::Vec3;
use foreplay_ground::Tornado;

/// How many times faster than in nature the iron takes on heat.
pub const HURRY: f32 = 180.0;
/// How far the heat reaches beside the axis, in radii of the whirl.
const REACH: f32 = 1.25;
/// Underside of the cloud, metres.
pub const CLOUD: f32 = 385.0;
/// When the whirl goes back up, seconds.
pub const LIFTS: f32 = 9.5;
/// The stone piers under the iron.
const PIER: f32 = 2.2;

/// Half the width of the square the tower fills at a height above its piers.
#[must_use]
pub fn half(y: f32) -> f32 {
    // the first three floors, where the legs meet, the top floor, the lantern, the aerials
    const AT: [(f32, f32); 8] = [(0.0, 62.5), (57.6, 35.4), (115.7, 20.5), (172.0, 13.5), (276.1, 8.3), (294.0, 4.6), (300.0, 3.0), (330.0, 2.0)];
    let y = y.clamp(0.0, 330.0);
    let w = AT.windows(2).find(|w| y <= w[1].0).unwrap_or(&AT[6..]);
    w[0].1 * (w[1].1 / w[0].1).powf((y - w[0].0) / (w[1].0 - w[0].0))
}

#[derive(Clone, Debug)]
pub struct Eiffel {
    /// Four joints a level, counted round the square from -x -z.
    pub frame: Frame,
    /// Where the joints stood.
    pub rest: Vec<Vec3>,
    pub fire: Tornado,
    /// Struts from each level to the next: the four chords come first.
    first: Vec<usize>,
}

impl Default for Eiffel {
    fn default() -> Self {
        Self::new()
    }
}

impl Eiffel {
    #[must_use]
    pub fn new() -> Self {
        let mut levels: Vec<f32> = [0.0, 14.0, 28.0, 42.0, 57.6, 72.0, 87.0, 101.0, 115.7].into();
        levels.extend((1..=20).map(|k| 115.7 + 8.02 * k as f32));
        levels.extend([285.0, 294.0, 300.0, 315.0, 330.0]);
        let mut frame = Frame::default();
        frame.drip = 0.12;
        // metal in one chord, m²: 10,000 t stand on the feet, and every level is stressed alike
        let metal = |y: f32| 0.45 * (-y / 85.0).exp() + 0.008;
        let mut first = Vec::new();
        for (i, &y) in levels.iter().enumerate() {
            let w = half(y);
            for (x, z) in [(-w, -w), (w, -w), (w, w), (-w, w)] {
                frame.joint(Vec3::new(x, y + PIER, z), i == 0);
            }
            if i == 0 {
                continue;
            }
            first.push(frame.struts.len());
            let (a, b) = (4 * (i - 1), 4 * i);
            let mut join = |p: usize, q: usize, area: f32| {
                const R: f32 = 0.7;
                frame.member(p, q, R, area / (2.0 * std::f32::consts::PI * R), 1);
                // riveted from plates and angles of about 15 mm: that is what heats, not the whole
                frame.struts.last_mut().expect("just made").heat.thinness = 1.0 / 0.015;
            };
            let m = metal(y);
            for k in 0..4 {
                join(a + k, b + k, m);
            }
            for k in 0..4 {
                let l = (k + 1) % 4;
                join(b + k, b + l, m * 0.4);
                join(a + k, b + l, m * 0.4);
                join(a + l, b + k, m * 0.4);
            }
            join(b, b + 2, m * 0.3);
            join(b + 1, b + 3, m * 0.3);
        }
        // the finer lattice, floors and lifts: what is missing to the weight above each level
        let above = |y: f32| 1.0e7 * (-y / 85.0).exp();
        for (i, w) in levels.windows(2).enumerate() {
            let own: f32 = frame.struts[first[i]..].iter().take(18).map(|s| s.metal() * crate::steel::DENSITY).sum();
            let load = (above(w[0]) - above(w[1]) - own).max(0.0) / 4.0;
            for j in &mut frame.joints[4 * (i + 1)..4 * (i + 2)] {
                j.load = load;
            }
        }
        let rest = frame.joints.iter().map(|j| j.at).collect();
        let fire = Tornado { foot: [0.0; 3], tall: CLOUD + 40.0, core: 8.0, speed: 70.0, walk: [-6.0, 1.5], time: 0.0 };
        Self { frame, rest, fire, first }
    }

    /// Lower end of the fire, `t` seconds after the start.
    #[must_use]
    pub fn tip(t: f32) -> f32 {
        let k = ((t - 1.0) / 4.5).clamp(0.0, 1.0);
        // and back up again: what it leaves behind is the point
        let l = ((t - LIFTS) / 3.0).clamp(0.0, 1.0);
        CLOUD + 15.0 - 300.0 * (k * k * (3.0 - 2.0 * k) - l * l * (3.0 - 2.0 * l))
    }

    /// Fire in the cloud, 0 to 1.
    #[must_use]
    pub fn cloud_glow(t: f32) -> f32 {
        let left = 1.0 - 0.45 * ((t - LIFTS - 1.0) / 5.0).clamp(0.0, 1.0);
        left * (t / 2.5).clamp(0.0, 1.0).powi(2) * (0.85 + 0.15 * (t * 7.0).sin() * (t * 3.1).sin())
    }

    /// Moves the whirl and gives the fire it carries.
    pub fn whirl(&mut self, t: f32, dt: f32) -> Vec<Source> {
        self.fire.time += dt;
        // once it is back in the cloud the wind dies down, and smoke rises as it likes
        self.fire.speed = 70.0 * (1.0 - 0.9 * ((t - LIFTS - 3.0) / 2.5).clamp(0.0, 1.0));
        // it comes down beside the tower and then walks into its upper half
        let k = ((t - 3.5) / 3.0).clamp(0.0, 1.0);
        let to = Vec3::new(-58.0, 0.0, 22.0).lerp(Vec3::new(-18.0, 0.0, 6.0), k * k * (3.0 - 2.0 * k));
        let now = self.fire.spine(240.0);
        self.fire.foot[0] += to.x - now[0];
        self.fire.foot[2] += to.z - now[2];
        let tip = Self::tip(t);
        let mut v = Vec::new();
        const STRANDS: usize = 3;
        const HIGH: usize = 13;
        if tip > CLOUD + 10.0 {
            return v;
        }
        for i in 0..HIGH {
            let y = tip + (CLOUD + 20.0 - tip) * i as f32 / (HIGH - 1) as f32;
            if y > CLOUD + 12.0 {
                continue;
            }
            let (mid, r) = (Vec3::from(self.fire.spine(y)), self.fire.radius(y));
            let up = (CLOUD + 20.0 - tip) / (HIGH - 1) as f32;
            for s in 0..STRANDS {
                // the strands wind round the axis as the wind does
                let turn = |y: f32| s as f32 * 2.0944 + y * 0.022 + self.fire.time * self.fire.speed / 28.0;
                let out = |a: f32| Vec3::new(a.cos(), 0.0, -a.sin());
                let (a, b) = (turn(y), turn(y + up));
                let round = Vec3::new(-a.sin(), 0.0, -a.cos());
                let from = mid + out(a) * r * 0.45;
                let to = Vec3::from(self.fire.spine(y + up)) + out(b) * self.fire.radius(y + up) * 0.45;
                let wide = |r: f32| 3.4 + 0.16 * r;
                v.push(Source {
                    velocity: round * self.fire.speed * 0.7 - Vec3::Y * if i < 3 { 30.0 } else { 6.0 },
                    grip: 3.0,
                    heat: 1250.0,
                    fuel: 0.9,
                    soot: 0.1,
                    rate: 6.0,
                    ragged: 1.1,
                    rag_size: 5.0,
                    to,
                    radius: [wide(r), wide(self.fire.radius(y + up))],
                    ..Source::ball(from, wide(r))
                });
            }
        }
        v
    }

    /// How hard the paint burns, 0 to 1. The tower wears about 60 tonnes of it, in many coats of
    /// oil and lead: on hot iron that chars, smokes black and comes off in sheets.
    fn paint(t: f32) -> f32 {
        ((t - 4.5) / 2.5).clamp(0.0, 1.0) * (-(t - LIFTS - 2.0).max(0.0) / 9.0).exp()
    }

    /// Struts hot enough to char their paint.
    fn charring(&self) -> Vec<usize> {
        let f = &self.frame;
        (0..f.struts.len()).filter(|&i| !f.struts[i].parted && f.struts[i].heat.temperature > 640.0 && f.struts[i].heat.temperature < 1900.0).collect()
    }

    /// Black smoke and small flames from the hot iron, at most `most` sources.
    #[must_use]
    pub fn smoulder(&self, t: f32, most: usize) -> Vec<Source> {
        let (hot, paint) = (self.charring(), Self::paint(t));
        if hot.is_empty() || paint < 0.02 {
            return Vec::new();
        }
        let many = most.min(hot.len());
        (0..many)
            .map(|k| {
                let i = hot[k * hot.len() / many];
                let s = &self.frame.struts[i];
                let [a, b] = s.ends.map(|e| self.frame.joints[e].at);
                // it flares up here and there
                let flare = 0.5 + 0.5 * (t * (1.1 + 0.13 * (i % 7) as f32) + i as f32 * 2.4).sin();
                Source {
                    velocity: Vec3::new(0.0, 7.0 + 5.0 * flare, 0.0),
                    grip: 1.2,
                    heat: 420.0 + 380.0 * flare,
                    soot: (0.8 + 2.4 * flare * flare) * paint,
                    fuel: 0.55 * paint * flare * flare,
                    spent: 0.3,
                    rate: 3.0 + 3.0 * flare,
                    ragged: 1.0,
                    rag_size: 4.0,
                    soft: 0.7,
                    ..Source::ball(a.lerp(b, 0.5 + 0.4 * (i as f32 * 1.7).sin()), 3.6 + 2.2 * flare)
                }
            })
            .collect()
    }

    /// Charred paint that comes off during `dt` seconds. The sheets are drawn up to 2.2 m long,
    /// bigger than most would be, or nothing of them would show from the far end of the park.
    pub fn flakes(&self, t: f32, dt: f32, dice: &mut impl FnMut() -> f32) -> Vec<Flake> {
        let (hot, paint) = (self.charring(), Self::paint(t));
        if hot.is_empty() {
            return Vec::new();
        }
        let many = (1900.0 * paint * dt + dice()) as usize;
        (0..many)
            .map(|_| {
                let s = &self.frame.struts[hot[((dice() * hot.len() as f32) as usize).min(hot.len() - 1)]];
                let [a, b] = s.ends.map(|e| self.frame.joints[e].at);
                let aside = Vec3::new(dice() - 0.5, dice() - 0.5, dice() - 0.5) * 5.0;
                let size = 0.28 + 0.85 * dice().powi(3);
                Flake::new(a.lerp(b, dice()) + aside, aside * 5.0 + Vec3::Y * 4.0, size, s.heat.temperature.min(1500.0) * (0.75 + 0.3 * dice()), 7.0 + 5.0 * dice(), dice())
            })
            .collect()
    }

    /// Heats and bends the tower for `dt` seconds.
    pub fn step(&mut self, t: f32, dt: f32) {
        let (fire, tip) = (self.fire, Self::tip(t));
        // it cools slower, or there would be nothing to see
        let hurry = if t < LIFTS + 1.0 { HURRY } else { 1.0 };
        self.frame.step(dt, hurry, 0.0, |p| {
            let c = fire.spine(p.y);
            let off = (p.x - c[0]).hypot(p.z - c[2]) / (fire.radius(p.y) * REACH);
            let inside = (-off.powi(4)).exp() * ((p.y - tip) / 25.0).clamp(0.0, 1.0);
            (293.0 + 1650.0 * inside, 45.0 * inside)
        });
    }

    /// For each joint its place and temperature in 1000 K, and for each level its height when new,
    /// half its width, whether it still hangs on the level above, and how much of it has melted.
    #[must_use]
    pub fn skeleton(&self) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let f = &self.frame;
        let mut heat = vec![[0.0f32; 2]; f.joints.len()];
        for s in &f.struts {
            for e in s.ends {
                heat[e][0] += s.heat.temperature * 0.001;
                heat[e][1] += 1.0;
            }
        }
        let joints = f.joints.iter().zip(&heat).map(|(j, h)| j.at.extend(h[0] / h[1].max(1.0)).to_array()).collect();
        let levels = (0..self.rest.len() / 4)
            .map(|i| {
                let r = self.rest[4 * i + 2];
                let (whole, melted) = self.first.get(i).map_or((1.0, 0.0), |&s| {
                    let c = &f.struts[s..s + 4];
                    (f32::from(u8::from(c.iter().any(|s| !s.parted))), c.iter().map(|s| s.heat.melted).sum::<f32>() / 4.0)
                });
                [r.y, r.x, whole, melted]
            })
            .collect();
        (joints, levels)
    }
}
