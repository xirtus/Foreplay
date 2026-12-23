// SPDX-License-Identifier: MPL-2.0
//! Steel and iron in a fire: how fast they heat, what strength is left, how they glow, and bars
//! that sag, draw out thin, part and drip.
//!
//! The shares of strength and stiffness are the ones of the European fire design rules for
//! structural steel (EN 1993-1-2, table 3.1), as is the heating rule (section 4.2.5).

use bevy_math::Vec3;

/// Steel starts to run here, K.
pub const MELTS: f32 = 1770.0;
const DENSITY: f32 = 7850.0;
const STEFAN: f32 = 5.67e-8;
/// Heat that melting takes up, as kelvin of warming.
const MELT_HEAT: f32 = 360.0;

fn table(t: f32, rows: &[(f32, f32)]) -> f32 {
    let c = t - 273.15;
    if c <= rows[0].0 {
        return rows[0].1;
    }
    for w in rows.windows(2) {
        if c <= w[1].0 {
            return w[0].1 + (w[1].1 - w[0].1) * (c - w[0].0) / (w[1].0 - w[0].0);
        }
    }
    0.0
}

/// Share of the yield strength left at `t` kelvin.
#[must_use]
pub fn strength(t: f32) -> f32 {
    table(t, &[(400.0, 1.0), (500.0, 0.78), (600.0, 0.47), (700.0, 0.23), (800.0, 0.11), (900.0, 0.06), (1000.0, 0.04), (1100.0, 0.02), (1200.0, 0.0)])
}

/// Share of the stiffness left at `t` kelvin.
#[must_use]
pub fn stiffness(t: f32) -> f32 {
    table(t, &[(100.0, 1.0), (200.0, 0.9), (300.0, 0.8), (400.0, 0.7), (500.0, 0.6), (600.0, 0.31), (700.0, 0.13), (800.0, 0.09), (900.0, 0.0675), (1000.0, 0.045), (1100.0, 0.0225), (1200.0, 0.0)])
}

/// Heat to warm a kilogram by a kelvin, with the bump where the crystal changes.
#[must_use]
pub fn specific_heat(t: f32) -> f32 {
    let c = t - 273.15;
    if c < 600.0 {
        425.0 + 0.773 * c - 1.69e-3 * c * c + 2.22e-6 * c * c * c
    } else if c < 735.0 {
        666.0 + 13002.0 / (738.0 - c)
    } else if c < 900.0 {
        545.0 + 17820.0 / (c - 731.0)
    } else {
        650.0
    }
}

/// Light a hot surface gives off, 1 in red at 1500 K (as `foreplay_veil::Look::fire`). It can first
/// be seen at about 800 K.
#[must_use]
pub fn glow(t: f32) -> Vec3 {
    if t < 750.0 {
        return Vec3::ZERO;
    }
    let x = 1000.0 / t - 1.0 / 1.5;
    Vec3::new(1.0, 0.19 * (-3.2 * x).exp(), 0.012 * (-8.1 * x).exp()) * (-23.2 * x).exp()
}

/// The temperature of one member, taken as even through its thickness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Member {
    /// Surface over volume, 1/m: 2 / thickness for a plate heated on both sides (100 for 20 mm).
    pub thinness: f32,
    /// K
    pub temperature: f32,
    /// Share that has melted.
    pub melted: f32,
}

impl Member {
    /// At outside temperature.
    #[must_use]
    pub fn new(thinness: f32) -> Self {
        Self { thinness, temperature: 293.0, melted: 0.0 }
    }

    /// Stands `dt` seconds in gas at `gas` kelvin that goes past at `speed` m/s. `hurry` makes it
    /// heat that many times faster than in nature: real beams take minutes, films do not.
    pub fn step(&mut self, dt: f32, gas: f32, speed: f32, hurry: f32) {
        const BITS: u32 = 4;
        let dt = dt * hurry / BITS as f32;
        for _ in 0..BITS {
            let t = self.temperature;
            let carried = 25.0 + 6.0 * speed.max(0.0).powf(0.8);
            // never past the gas in one go, however thin the member is
            let pull = 0.7 * STEFAN * (gas * gas + t * t) * (gas + t) + carried;
            let k = 1.0 - (-dt * pull * self.thinness / (DENSITY * specific_heat(t))).exp();
            self.warm((gas - t) * k);
        }
    }

    /// Adds heat, counted in kelvin of warming, past melting if need be.
    pub fn warm(&mut self, mut by: f32) {
        if by > 0.0 {
            let up = by.min((MELTS - self.temperature).max(0.0));
            self.temperature += up;
            by -= up;
            let m = (by / MELT_HEAT).min(1.0 - self.melted);
            self.melted += m;
            self.temperature += by - m * MELT_HEAT;
        } else {
            let down = by.max((MELTS - self.temperature).min(0.0));
            self.temperature += down;
            by -= down;
            let m = (-by / MELT_HEAT).min(self.melted);
            self.melted -= m;
            self.temperature += by + m * MELT_HEAT;
        }
    }

    #[must_use]
    pub fn strength(&self) -> f32 {
        strength(self.temperature)
    }

    #[must_use]
    pub fn stiffness(&self) -> f32 {
        stiffness(self.temperature)
    }

    #[must_use]
    pub fn glow(&self) -> Vec3 {
        glow(self.temperature)
    }
}

/// One point of a [`Bar`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knot {
    pub at: Vec3,
    pub velocity: Vec3,
    /// Cannot move: bolted to something that stands.
    pub held: bool,
    /// Radius of the piece from here to the next knot, metres.
    pub radius: f32,
    pub heat: Member,
    /// Molten metal hanging here, m³.
    pub bead: f32,
    /// The piece from here to the next knot has parted.
    pub parted: bool,
    rest: f32,
    bend: Vec3,
}

/// Molten metal in the air.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drop {
    pub at: Vec3,
    pub velocity: Vec3,
    pub radius: f32,
    pub temperature: f32,
}

/// A bar that gives way as it heats. Cold it is stiff; soft it bends for good under its own weight,
/// draws out thin where it is hottest and parts there; molten metal runs down it and drips.
#[derive(Clone, Debug, PartialEq)]
pub struct Bar {
    pub knots: Vec<Knot>,
    pub drops: Vec<Drop>,
    /// Weight it carries besides its own, as a multiple of its own.
    pub load: f32,
}

impl Bar {
    /// A straight bar in `pieces` pieces, held at both ends or at the first only.
    #[must_use]
    pub fn new(from: Vec3, to: Vec3, radius: f32, pieces: usize, both_ends: bool) -> Self {
        let n = pieces.max(2);
        let step = (to - from) / n as f32;
        let knots = (0..=n)
            .map(|i| Knot {
                at: from + step * i as f32,
                velocity: Vec3::ZERO,
                held: i == 0 || (both_ends && i == n),
                radius,
                heat: Member::new(2.0 / radius),
                bead: 0.0,
                parted: false,
                rest: step.length(),
                bend: Vec3::ZERO,
            })
            .collect();
        Self { knots, drops: Vec::new(), load: 1.0 }
    }

    /// Metal in the bar and its beads, m³.
    #[must_use]
    pub fn volume(&self) -> f32 {
        let n = self.knots.len();
        self.knots.iter().take(n - 1).map(|k| std::f32::consts::PI * k.radius * k.radius * k.rest).sum::<f32>() + self.knots.iter().map(|k| k.bead).sum::<f32>()
    }

    /// Moves on by `dt`. `gas` gives the temperature (K) and speed (m/s) of the gas at a place;
    /// `floor` is where drops stop.
    pub fn step(&mut self, dt: f32, hurry: f32, floor: f32, gas: impl Fn(Vec3) -> (f32, f32)) {
        for k in &mut self.knots {
            let (t, v) = gas(k.at);
            k.heat.step(dt, t, v, hurry);
        }
        self.conduct(dt * hurry);
        const BITS: u32 = 6;
        for _ in 0..BITS {
            self.move_on(dt / BITS as f32);
        }
        self.run(dt);
        for d in &mut self.drops {
            d.velocity.y -= 9.81 * dt;
            d.at += d.velocity * dt;
            // small drops cool fast
            d.temperature -= dt * (d.temperature - 293.0) * 0.012 / d.radius.max(0.005);
        }
        self.drops.retain(|d| d.at.y > floor);
    }

    fn conduct(&mut self, dt: f32) {
        const SPREADS: f32 = 1.2e-5;
        for i in 1..self.knots.len() {
            let [a, b] = [self.knots[i - 1], self.knots[i]];
            if a.parted {
                continue;
            }
            let k = (SPREADS * dt / (a.rest * a.rest)).min(0.25);
            let q = (a.heat.temperature - b.heat.temperature) * k;
            self.knots[i - 1].heat.warm(-q);
            self.knots[i].heat.warm(q);
        }
    }

    fn move_on(&mut self, dt: f32) {
        let n = self.knots.len();
        let before: Vec<Vec3> = self.knots.iter().map(|k| k.at).collect();
        for k in self.knots.iter_mut().filter(|k| !k.held) {
            k.velocity.y -= 9.81 * dt;
            k.velocity *= 1.0 - 0.8 * dt;
            k.at += k.velocity * dt;
        }
        let free = |k: &Knot| if k.held { 0.0 } else { 1.0 };
        let mut pulled = vec![0.0f32; n];
        for _ in 0..24 {
            for i in 0..n - 1 {
                let (a, b) = (self.knots[i], self.knots[i + 1]);
                let w = free(&a) + free(&b);
                if a.parted || w == 0.0 {
                    continue;
                }
                let d = b.at - a.at;
                let l = d.length().max(1e-6);
                let c = (l - a.rest) / w;
                pulled[i] += c;
                self.knots[i].at += d / l * c * free(&a);
                self.knots[i + 1].at -= d / l * c * free(&b);
            }
            // keep the shape: the middle of three stays where the bend it has got used to puts it
            for i in 1..n - 1 {
                let (a, b, c) = (self.knots[i - 1], self.knots[i], self.knots[i + 1]);
                if a.parted || b.parted {
                    continue;
                }
                let off = b.at - (a.at + c.at) * 0.5 - b.bend;
                let stiff = 0.9 * stiffness(b.heat.temperature).sqrt();
                let w = free(&b) + 0.25 * (free(&a) + free(&c));
                if w <= 0.0 || stiff <= 0.0 {
                    continue;
                }
                let s = off * stiff / w;
                self.knots[i].at -= s * free(&b);
                self.knots[i - 1].at += s * 0.5 * free(&a);
                self.knots[i + 1].at += s * 0.5 * free(&c);
            }
        }
        for (k, b) in self.knots.iter_mut().zip(&before) {
            k.velocity = (k.at - *b) / dt;
        }
        for i in 0..n {
            let t = self.knots[i].heat.temperature;
            let (soft, fluid) = (1.0 - strength(t), ((t - 1300.0) / 500.0).clamp(0.0, 1.0));
            if i > 0 && i + 1 < n && soft > 0.05 {
                // a hot bar gets used to the shape it hangs in
                let now = self.knots[i].at - (self.knots[i - 1].at + self.knots[i + 1].at) * 0.5;
                let k = 1.0 - (-dt * 5.0 * soft.powi(3)).exp();
                let bend = self.knots[i].bend;
                self.knots[i].bend = bend + (now - bend) * k;
            }
            if i + 1 < n && !self.knots[i].parted && t > 1000.0 {
                // stretching: pull on the section over how thick the metal flows, as with honey
                let pull = (pulled[i].max(0.0) / (dt * dt)) * DENSITY * self.knots[i].rest * (1.0 + self.load);
                let flow = 3.0e9 * (-13.0 * ((t - 1000.0) / 800.0).min(1.0)).exp();
                let spare = (pull - 2.4e8 * strength(t)).max(0.0);
                let grow = (dt * (spare / (3.0 * flow)).min(6.0) * (0.15 + fluid)).exp();
                let k = &mut self.knots[i];
                k.rest *= grow;
                k.radius /= grow.sqrt();
                k.heat.thinness = 2.0 / k.radius;
            }
        }
        let first = self.knots[0].radius.max(self.knots[n - 2].radius);
        for k in self.knots.iter_mut().take(n - 1) {
            k.parted |= k.radius < first * 0.22;
        }
    }

    /// Molten metal leaves the skin, runs down to the lowest place and drips from there.
    fn run(&mut self, dt: f32) {
        let n = self.knots.len();
        for i in 0..n - 1 {
            let k = &mut self.knots[i];
            if k.heat.melted <= 0.0 || k.parted {
                continue;
            }
            let all_ = std::f32::consts::PI * k.radius * k.radius * k.rest;
            let off = all_ * (1.0 - (-dt * 0.35 * k.heat.melted).exp());
            k.radius *= ((all_ - off) / all_).sqrt();
            k.bead += off;
        }
        for i in 0..n {
            let k = self.knots[i];
            if k.bead <= 0.0 {
                continue;
            }
            let mut low = (i, k.at.y);
            if i > 0 && !self.knots[i - 1].parted && self.knots[i - 1].at.y < low.1 {
                low = (i - 1, self.knots[i - 1].at.y);
            }
            if i + 1 < n && !k.parted && self.knots[i + 1].at.y < low.1 {
                low = (i + 1, self.knots[i + 1].at.y);
            }
            if low.0 != i {
                let share = k.bead * (1.0 - (-dt * 6.0).exp());
                self.knots[i].bead -= share;
                self.knots[low.0].bead += share;
            }
            // what surface tension can hold up; thick streams make bigger drops
            let r = (0.75 * k.bead / std::f32::consts::PI).cbrt();
            let most = 0.012 + 0.25 * k.radius;
            if r > most && low.0 == i {
                let v = 4.0 / 3.0 * std::f32::consts::PI * most.powi(3);
                self.knots[i].bead -= v;
                self.drops.push(Drop { at: k.at - Vec3::Y * (k.radius + most), velocity: k.velocity, radius: most, temperature: k.heat.temperature.max(MELTS) });
            }
        }
    }
}
