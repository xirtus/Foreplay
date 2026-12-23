// SPDX-License-Identifier: MPL-2.0
//! Wind made of moving blobs.
//!
//! A [`Puff`] is a soft ball (or an expanding shell) of moving air with a place, a size, a speed,
//! a spin and an outward rush. Puffs add up on top of the steady [`Wind`]. They are causes, not
//! decoration: they carry momentum, travel with the air the others make, widen and weaken, are
//! heard no faster than sound, go round [`Block`]s, push bodies, and lose what they give away.
//!
//! ```
//! use foreplay_ground::{Air, Puff, Wind};
//! let mut air = Air { wind: Wind { velocity: [4.0, 0.0], ..Default::default() }, ..Default::default() };
//! air.puffs.push(Puff::gust([0.0, 1.0, 0.0], 2.0, [0.0, 0.0, 12.0]));
//! let here = air.at([0.0, 1.0, 0.0]);
//! assert!(here[0] > 3.0 && here[2] > 11.0);
//! air.step(0.1);
//! ```
//!
//! The front of a blast crosses a person within milliseconds, faster than a game steps. Mark such
//! a puff with `front`: gas, dust and cloth feel it, but [`Air::on_body`] skips it, and the maker
//! of the blast gives bodies its impulse directly.

use crate::Wind;
use bytemuck::{Pod, Zeroable};

/// WGSL twin: `puff_at(puff, p)` and `block_wind(block, p, v)`.
pub const BLOW_WGSL: &str = include_str!("../shaders/blow.wgsl");

type V3 = [f32; 3];

/// Metres a second that news of a puff travels.
const SOUND: f32 = 343.0;

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V3, k: f32) -> V3 {
    a.map(|v| v * k)
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn len(a: V3) -> f32 {
    dot(a, a).sqrt()
}
fn turn(q: [f32; 4], v: V3) -> V3 {
    let u = [q[0], q[1], q[2]];
    add(v, mul(cross(u, add(cross(u, v), mul(v, q[3]))), 2.0))
}
fn back(q: [f32; 4], v: V3) -> V3 {
    turn([-q[0], -q[1], -q[2], q[3]], v)
}

/// The turn that brings +Y onto `axis`.
fn upright_to(axis: V3) -> [f32; 4] {
    let a = mul(axis, 1.0 / len(axis).max(1e-6));
    let w = 1.0 + a[1];
    if w < 1e-5 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let n = (a[2] * a[2] + a[0] * a[0] + w * w).sqrt();
    [a[2] / n, 0.0, -a[0] / n, w / n]
}

/// One blob of moving air, 96 bytes, the shader's `Puff`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Puff {
    pub at: V3,
    /// 1: a blast front, which bodies do not feel through the wind (see the module's words).
    pub front: f32,
    /// Three radii, metres. At one radius the push is down to 0.61 of the middle.
    pub size: V3,
    /// Speed away from the middle (from the spin axis when it spins), m/s; below 0 draws in.
    pub out: f32,
    /// Quaternion that turns the three radii.
    pub turn: [f32; 4],
    /// Speed of the air at the middle, m/s.
    pub push: V3,
    /// Speed along the spin axis (straight up without spin), m/s.
    pub lift: f32,
    /// Axis times the speed round it at one radius, m/s.
    pub spin: V3,
    /// Radius of a shell; 0 is a ball.
    pub shell: f32,
    /// Thickness of the shell.
    pub thick: f32,
    /// How far the news of it has travelled, metres.
    pub reach: f32,
    /// Seconds since it began, and seconds in which it fades to a third (0: it stays).
    pub age: f32,
    pub life: f32,
}

impl Default for Puff {
    fn default() -> Self {
        Self { at: [0.0; 3], front: 0.0, size: [1.0; 3], out: 0.0, turn: [0.0, 0.0, 0.0, 1.0], push: [0.0; 3], lift: 0.0, spin: [0.0; 3], shell: 0.0, thick: 1.0, reach: 1e9, age: 0.0, life: 0.0 }
    }
}

impl Puff {
    /// A ball of air on its way: a gust, a breath, the air a body drags along.
    #[must_use]
    pub fn gust(at: V3, radius: f32, push: V3) -> Self {
        Self { at, size: [radius; 3], push, life: 2.0 + radius, ..Self::default() }
    }

    /// Air turning round `axis`, `speed` m/s at `radius`, `tall` metres either way along the axis.
    #[must_use]
    pub fn whirl(at: V3, axis: V3, radius: f32, tall: f32, speed: f32) -> Self {
        Self { at, size: [radius, tall, radius], turn: upright_to(axis), spin: mul(axis, speed / len(axis).max(1e-6)), ..Self::default() }
    }

    /// A shell of air rushing outwards, for gas and dust; bodies are to get an impulse instead.
    #[must_use]
    pub fn blast(at: V3, radius: f32, thick: f32, out: f32) -> Self {
        Self { at, front: 1.0, shell: radius.max(0.01), thick, out, life: 0.4, ..Self::default() }
    }

    /// The velocity it adds at `p`, m/s.
    #[must_use]
    pub fn wind(&self, p: V3) -> V3 {
        let d = sub(p, self.at);
        let far = len(d);
        let heard = ((self.reach - far) * 0.5 + 1.0).clamp(0.0, 1.0);
        if heard <= 0.0 {
            return [0.0; 3];
        }
        if self.shell > 0.0 {
            let e = (far - self.shell) / self.thick.max(1e-3);
            if e.abs() > 4.0 {
                return [0.0; 3];
            }
            return mul(add(self.push, mul(d, self.out / far.max(1e-4))), (-0.5 * e * e).exp() * heard);
        }
        let mut q = back(self.turn, d);
        (0..3).for_each(|k| q[k] /= self.size[k]);
        let r2 = dot(q, q);
        if r2 > 18.0 {
            return [0.0; 3];
        }
        let w = (-0.5 * r2).exp() * heard;
        let s = len(self.spin);
        let axis = if s > 1e-6 { mul(self.spin, 1.0 / s) } else { [0.0, 1.0, 0.0] };
        let mut v = add(mul(self.push, w), mul(axis, self.lift * w));
        const ROOT_E: f32 = 1.648_721_3;
        if s > 1e-6 {
            let side = sub(d, mul(axis, dot(d, axis)));
            let r = turn(self.turn, q);
            let round = sub(r, mul(axis, dot(r, axis)));
            let n = len(side);
            if n > 1e-5 {
                let k = len(round) * w * ROOT_E / n;
                v = add(v, add(mul(cross(axis, side), s * k), mul(side, self.out * k)));
            }
        } else if self.out != 0.0 && far > 1e-5 {
            v = add(v, mul(d, self.out * r2.sqrt() * w * ROOT_E / far));
        }
        v
    }

    /// Cubic metres of air it moves, as if all went at full speed.
    #[must_use]
    pub fn volume(&self) -> f32 {
        15.749_61 * self.size.iter().product::<f32>()
    }

    /// The fastest air in it, about.
    #[must_use]
    pub fn strength(&self) -> f32 {
        len(self.push) + self.lift.abs() + len(self.spin) + self.out.abs()
    }

    /// Beyond this distance it does nothing.
    #[must_use]
    pub fn range(&self) -> f32 {
        if self.shell > 0.0 { self.shell + 4.0 * self.thick } else { 4.25 * self.size.iter().fold(0.0f32, |a, &b| a.max(b)) }
    }
}

/// Something solid that wind goes round: a wall, a tent, a car. 48 bytes, the shader's `Block`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Block {
    pub at: V3,
    /// 1 lets nothing through; a fence or a tree crown less.
    pub stops: f32,
    pub half: V3,
    pub pad: f32,
    pub turn: [f32; 4],
}

impl Block {
    #[must_use]
    pub fn new(at: V3, half: V3) -> Self {
        Self { at, stops: 1.0, half, pad: 0.0, turn: [0.0, 0.0, 0.0, 1.0] }
    }

    /// Distance to its surface (below 0 inside) and the way out, in its own axes.
    fn surface(&self, q: V3) -> (f32, V3) {
        let e: V3 = std::array::from_fn(|k| q[k].abs() - self.half[k]);
        let o = e.map(|v| v.max(0.0));
        let far = len(o);
        let sign = |k: usize| if q[k] < 0.0 { -1.0 } else { 1.0 };
        if far > 1e-5 {
            return (far, std::array::from_fn(|k| o[k] / far * sign(k)));
        }
        let k = (0..3).fold(0, |a, b| if e[b] > e[a] { b } else { a });
        let mut n = [0.0; 3];
        n[k] = sign(k);
        (e[k], n)
    }

    /// What is left of the wind `v` at `p`: nothing goes through, it runs faster along the sides
    /// and it is calm behind.
    #[must_use]
    pub fn shelter(&self, p: V3, v: V3) -> V3 {
        let (q, u) = (back(self.turn, sub(p, self.at)), back(self.turn, v));
        let (d, n) = self.surface(q);
        let near = self.half.iter().fold(f32::MAX, |a, &b| a.min(b));
        let wide = self.half.iter().fold(0.0f32, |a, &b| a.max(b));
        let s = len(u);
        if s < 1e-4 || d > 40.0 * wide {
            return v;
        }
        let k = (-d.max(0.0) / (0.6 * near + 0.15)).exp() * self.stops;
        let into = dot(u, n);
        let mut w = mul(sub(u, mul(n, into * k)), 1.0 + 0.35 * k * (1.0 - into.abs() / s));
        if d < 0.0 {
            w = mul(w, 1.0 - self.stops);
        }
        let a = mul(u, 1.0 / s);
        let x = dot(q, a);
        let long: f32 = (0..3).map(|k| self.half[k] * a[k].abs()).sum();
        let c = sub(q, mul(a, x));
        let h = (dot(self.half, self.half) - long * long).max(near * near).sqrt() * 0.8;
        let after = x - long * 0.6;
        if after > 0.0 {
            w = mul(w, 1.0 - 0.78 * self.stops * (-after / (5.0 * h.min(wide))).exp() * (-dot(c, c) / (h * h)).exp());
        }
        turn(self.turn, w)
    }
}

/// A body in the wind, as far as the wind cares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub at: V3,
    pub velocity: V3,
    /// Square metres it shows to the wind, times how badly it lets air by (a standing person: 0.7).
    pub area: f32,
    /// Kilograms.
    pub mass: f32,
}

/// All the wind there is.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Air {
    pub wind: Wind,
    pub puffs: Vec<Puff>,
    pub blocks: Vec<Block>,
}

/// Kilograms of air in a cubic metre.
pub const AIR: f32 = 1.2;

impl Air {
    fn steady(&self, p: V3) -> V3 {
        let [x, z] = self.wind.velocity;
        // the push goes with the square of the speed
        let g = crate::gust([p[0], p[2]], self.wind.drift, self.wind.gusts, 0.0).sqrt();
        [x * g, 0.0, z * g]
    }

    fn sum(&self, p: V3, skip: impl Fn(usize, &Puff) -> bool) -> V3 {
        let open = self.puffs.iter().enumerate().filter(|(i, f)| !skip(*i, f)).fold(self.steady(p), |v, (_, f)| add(v, f.wind(p)));
        self.blocks.iter().fold(open, |v, b| b.shelter(p, v))
    }

    /// Velocity of the air at a place, m/s.
    #[must_use]
    pub fn at(&self, p: V3) -> V3 {
        self.sum(p, |_, _| false)
    }

    /// The puffs that touch the box from `lo` to `hi`, strongest first, `most` at the most.
    #[must_use]
    pub fn near(&self, lo: V3, hi: V3, most: usize) -> Vec<Puff> {
        let mut v: Vec<Puff> = self
            .puffs
            .iter()
            .filter(|f| {
                let d: V3 = std::array::from_fn(|k| (lo[k] - f.at[k]).max(f.at[k] - hi[k]).max(0.0));
                len(d) < f.range()
            })
            .copied()
            .collect();
        v.sort_by(|a, b| b.strength().total_cmp(&a.strength()));
        v.truncate(most);
        v
    }

    /// Lets time pass: the steady wind blows on, puffs ride on the air of the others, widen, slow
    /// down so that no momentum is made, slide along blocks and fade.
    pub fn step(&mut self, dt: f32) {
        self.wind.advance(dt);
        let ride: Vec<V3> = (0..self.puffs.len())
            .map(|i| {
                let f = &self.puffs[i];
                if f.shell > 0.0 || f.life <= 0.0 { [0.0; 3] } else { add(self.sum(f.at, |j, _| j == i), mul(f.push, 0.5)) }
            })
            .collect();
        for (f, v) in self.puffs.iter_mut().zip(ride) {
            f.age += dt;
            f.reach = (f.reach + SOUND * dt).min(1e9);
            if f.shell > 0.0 {
                f.shell += f.out.max(SOUND * f32::from(u8::from(f.front > 0.5))) * dt;
            }
            if f.life <= 0.0 {
                continue;
            }
            f.at = add(f.at, mul(v, dt));
            for b in &self.blocks {
                let (d, n) = b.surface(back(b.turn, sub(f.at, b.at)));
                let room = 0.5 * f.size[0].min(1.0) - d;
                if room > 0.0 {
                    f.at = add(f.at, mul(turn(b.turn, n), room));
                }
            }
            let fade = (-dt / f.life).exp();
            if f.shell > 0.0 {
                (f.out, f.push) = (f.out * fade, mul(f.push, fade));
                continue;
            }
            // mixing with the air around: a tenth of its speed goes into its width
            let before = f.volume();
            let grow = 0.10 * f.strength() * dt;
            f.size.iter_mut().for_each(|s| *s += grow);
            let k = before / f.volume();
            (f.push, f.lift, f.out, f.spin) = (mul(f.push, k * fade), f.lift * k * fade, f.out * k * fade, mul(f.spin, k * fade));
        }
        self.puffs.retain(|f| f.life <= 0.0 || f.strength() > 0.05);
    }

    /// The push on a body during `dt`, in N s (divide by its mass for the change of velocity). The
    /// puffs give this momentum away: whoever stands in front takes the wind out of a gust.
    pub fn on_body(&mut self, b: &Body, dt: f32) -> V3 {
        let past = sub(self.sum(b.at, |_, f| f.front > 0.5), b.velocity);
        let speed = len(past);
        if speed < 1e-4 {
            return [0.0; 3];
        }
        // never faster than the air itself, however long the step
        let k = 0.5 * AIR * b.area * speed;
        let push = mul(past, b.mass * (1.0 - (-k * dt / b.mass.max(1e-6)).exp()));
        let share: Vec<f32> = self.puffs.iter().map(|f| if f.front > 0.5 || f.life <= 0.0 { 0.0 } else { len(f.wind(b.at)) }).collect();
        let all = share.iter().sum::<f32>() + len(self.steady(b.at));
        for (f, s) in self.puffs.iter_mut().zip(share) {
            if s > 0.0 {
                let had = AIR * f.volume();
                let give = mul(push, -s / all / had);
                f.push = add(f.push, give);
            }
        }
        push
    }

    /// A moving body drags air along and leaves it behind: call it now and then, with the seconds
    /// since the last time. Running past a flame bends it, a lorry pulls dust off the road.
    pub fn stir(&mut self, b: &Body, dt: f32) {
        let past = sub(b.velocity, self.at(b.at));
        let speed = len(past);
        if speed < 0.3 {
            return;
        }
        let radius = (b.area * 0.5).sqrt().max(0.05);
        let mut f = Puff::gust(b.at, radius, [0.0; 3]);
        f.size = [radius, radius, radius];
        // the drag of the body, in as much air as it has gone through
        let gave = 0.5 * AIR * b.area * speed * dt;
        let air = AIR * f.volume();
        f.push = mul(past, (gave / air).min(0.8));
        f.life = 0.8 + radius;
        self.puffs.push(f);
    }
}

/// A tornado as a chain of whirls on a leaning, writhing spine, drawing in at its foot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tornado {
    pub foot: V3,
    pub tall: f32,
    /// Radius of the fastest wind at the ground, metres.
    pub core: f32,
    /// That wind, m/s: 40 tears tents away, 90 takes houses apart.
    pub speed: f32,
    /// Its walk, m/s along x and z.
    pub walk: [f32; 2],
    pub time: f32,
}

impl Tornado {
    /// Middle of the funnel at a height.
    #[must_use]
    pub fn spine(&self, y: f32) -> V3 {
        let f = (y / self.tall).clamp(0.0, 1.0);
        let t = self.time;
        let sway = self.core * 2.6 * f;
        let lean = 0.16 * self.tall * f * f;
        let s = (self.walk[0].powi(2) + self.walk[1].powi(2)).sqrt().max(0.1);
        [
            self.foot[0] + self.walk[0] / s * lean + sway * (f * 5.0 - t * 0.55).sin(),
            self.foot[1] + y,
            self.foot[2] + self.walk[1] / s * lean + sway * (f * 4.1 - t * 0.43 + 1.3).cos() - sway * 0.27,
        ]
    }

    #[must_use]
    pub fn radius(&self, y: f32) -> f32 {
        let f = (y / self.tall).clamp(0.0, 1.0);
        self.core * (1.0 + 0.5 * f + 3.2 * f * f * f)
    }

    /// `n` whirls from the ground up, the lowest with the inflow, and small ones dancing round it.
    #[must_use]
    pub fn puffs(&self, n: usize) -> Vec<Puff> {
        let mut v: Vec<Puff> = (0..n)
            .map(|k| {
                let step = self.tall / n as f32;
                let y = step * (k as f32 + 0.5);
                let (a, b) = (self.spine(y - 0.5 * step), self.spine(y + 0.5 * step));
                let r = self.radius(y);
                // the neighbours overlap: together they give `speed`
                let mut f = Puff::whirl(self.spine(y), sub(b, a), r, step * 0.62, self.speed * 0.64 * (self.core / r).powf(0.7));
                f.lift = self.speed * 0.42 * (self.core / r).powf(0.6);
                f.out = if k == 0 { -0.30 * self.speed } else { 0.04 * self.speed };
                f
            })
            .collect();
        for k in 0..3 {
            let a = self.time * (2.1 + 0.3 * k as f32) + k as f32 * 2.1;
            let r = self.core * (1.15 + 0.3 * (self.time * 0.7 + k as f32).sin());
            let at = [self.foot[0] + a.cos() * r, self.foot[1] + self.core * 0.7, self.foot[2] - a.sin() * r];
            let mut f = Puff::whirl(at, [0.0, 1.0, 0.0], self.core * 0.32, self.core * 0.9, self.speed * 0.35);
            f.lift = self.speed * 0.25;
            v.push(f);
        }
        v
    }

    pub fn step(&mut self, dt: f32) {
        self.time += dt;
        self.foot[0] += self.walk[0] * dt;
        self.foot[2] += self.walk[1] * dt;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: V3, b: V3, by: f32) -> bool {
        len(sub(a, b)) < by
    }

    #[test]
    fn puffs_add_up_on_the_steady_wind() {
        let a = Puff::gust([0.0, 1.0, 0.0], 2.0, [5.0, 0.0, 0.0]);
        let b = Puff::whirl([3.0, 1.0, 0.0], [0.0, 1.0, 0.0], 1.0, 2.0, 8.0);
        let air = Air { wind: Wind { velocity: [0.0, 3.0], ..Default::default() }, puffs: vec![a, b], blocks: vec![] };
        let p = [2.0, 1.2, 0.4];
        assert!(close(air.at(p), add([0.0, 0.0, 3.0], add(a.wind(p), b.wind(p))), 1e-4));
        // the whirl is fastest at one radius, and turns: the other side goes the other way
        let v = |x: f32| b.wind([3.0 + x, 1.0, 0.0])[2];
        assert!((v(1.0).abs() - 8.0).abs() < 1e-3 && (v(1.0) + v(-1.0)).abs() < 1e-3, "{} {}", v(1.0), v(-1.0));
        assert!(v(0.6).abs() < 8.0 && v(1.6).abs() < 8.0);
    }

    #[test]
    fn a_gust_travels_widens_and_makes_no_momentum() {
        let mut air = Air { puffs: vec![Puff { life: 1e6, ..Puff::gust([0.0, 5.0, 0.0], 1.0, [10.0, 0.0, 0.0]) }], ..Default::default() };
        let p = |a: &Air| a.puffs[0].push[0] * a.puffs[0].volume();
        let first = p(&air);
        for _ in 0..60 {
            air.step(1.0 / 60.0);
        }
        let f = air.puffs[0];
        assert!((p(&air) / first - 1.0).abs() < 1e-3);
        assert!(f.at[0] > 1.0 && f.size[0] > 1.3 && f.push[0] < 6.0, "{f:?}");
    }

    #[test]
    fn a_wall_stops_the_wind_and_shelters_what_is_behind() {
        let mut air = Air { wind: Wind { velocity: [10.0, 0.0], ..Default::default() }, ..Default::default() };
        air.blocks.push(Block::new([0.0, 2.0, 0.0], [0.3, 2.0, 4.0]));
        let at = |x: f32, y: f32, z: f32| air.at([x, y, z]);
        assert!(at(-0.31, 1.5, 0.0)[0].abs() < 0.7, "through the wall: {:?}", at(-0.31, 1.5, 0.0));
        assert!(at(1.5, 1.5, 0.0)[0] < 4.0, "behind: {:?}", at(1.5, 1.5, 0.0));
        assert!(at(0.0, 4.15, 0.0)[0] > 10.5, "over the top: {:?}", at(0.0, 4.15, 0.0));
        assert!((at(-30.0, 1.5, 0.0)[0] - 10.0).abs() < 0.1 && at(80.0, 1.5, 0.0)[0] > 9.0);
    }

    #[test]
    fn a_body_takes_from_the_gust_what_it_gets() {
        let mut air = Air { puffs: vec![Puff::gust([0.0, 1.0, 0.0], 1.5, [20.0, 0.0, 0.0])], ..Default::default() };
        let had = air.puffs[0].push[0] * air.puffs[0].volume() * AIR;
        let b = Body { at: [0.0, 1.0, 0.0], velocity: [0.0; 3], area: 0.7, mass: 75.0 };
        let got = air.on_body(&b, 0.1);
        let has = air.puffs[0].push[0] * air.puffs[0].volume() * AIR;
        // half of 1.2 kg/m3 x 0.7 m2 x 20 m/s squared = 168 N
        assert!((got[0] - 16.8).abs() < 0.3, "{got:?}");
        assert!((had - has - got[0]).abs() < 0.02 * had);
        // a feather is never thrown faster than the air
        let f = air.on_body(&Body { mass: 0.001, ..b }, 0.1);
        assert!(f[0] / 0.001 <= 20.0);
    }

    #[test]
    fn a_blast_arrives_with_the_speed_of_sound_and_spares_bodies() {
        let mut air = Air { puffs: vec![Puff::blast([0.0; 3], 1.0, 2.0, 60.0)], ..Default::default() };
        let far = [100.0, 0.0, 0.0];
        assert!(len(air.at(far)) < 1e-3);
        let mut peak = (0.0, 0.0);
        for k in 0..400 {
            air.step(0.001);
            let v = air.at(far)[0];
            if v > peak.0 {
                peak = (v, k as f32 * 0.001);
            }
        }
        assert!((peak.1 - 99.0 / SOUND).abs() < 0.01 && peak.0 > 20.0, "{peak:?}");
        let mut air = Air { puffs: vec![Puff::blast([0.0; 3], 5.0, 2.0, 60.0)], ..Default::default() };
        assert_eq!(air.on_body(&Body { at: [5.0, 0.0, 0.0], velocity: [0.0; 3], area: 0.7, mass: 75.0 }, 0.01), [0.0; 3]);
    }

    #[test]
    fn a_runner_leaves_a_wake() {
        let mut air = Air::default();
        air.stir(&Body { at: [0.0, 1.0, 0.0], velocity: [6.0, 0.0, 0.0], area: 0.7, mass: 75.0 }, 0.1);
        let v = air.at([0.0, 1.0, 0.0]);
        assert!(v[0] > 0.3 && v[0] < 6.0, "{v:?}");
        for _ in 0..200 {
            air.step(0.05);
        }
        assert!(len(air.at([1.0, 1.0, 0.0])) < 0.3);
    }

    #[test]
    fn a_tornado_turns_draws_in_and_lifts() {
        let t = Tornado { foot: [0.0; 3], tall: 200.0, core: 8.0, speed: 50.0, walk: [3.0, 0.0], time: 0.0 };
        let air = Air { puffs: t.puffs(16), ..Default::default() };
        let c = t.spine(6.0);
        let round: Vec<(f32, f32, f32)> = (0..16)
            .map(|k| {
                let (s, a) = (k as f32 * std::f32::consts::TAU / 16.0).sin_cos();
                let v = air.at([c[0] + a * 9.0, 6.0, c[2] - s * 9.0]);
                (v[0] * -s - v[2] * a, v[0] * a - v[2] * s, v[1])
            })
            .collect();
        let mean = |f: fn(&(f32, f32, f32)) -> f32| round.iter().map(f).sum::<f32>() / 16.0;
        let (turns, out, up) = (mean(|v| v.0), mean(|v| v.1), mean(|v| v.2));
        assert!((35.0..65.0).contains(&turns), "round {turns}");
        assert!(out < -4.0 && up > 5.0, "out {out}, up {up}");
        assert!(len(air.at([150.0, 5.0, 0.0])) < 1.0);
    }

    #[test]
    fn sizes_match_the_shader_and_it_compiles() {
        assert_eq!((size_of::<Puff>(), size_of::<Block>()), (96, 48));
        let src = format!("{BLOW_WGSL}\n@group(0) @binding(0) var<storage, read> puffs: array<Puff>;\n@group(0) @binding(1) var<storage, read> blocks: array<Block>;\n@group(0) @binding(2) var<storage, read_write> o: vec4f;\n@compute @workgroup_size(1) fn main() {{ o = vec4f(block_wind(blocks[0], vec3f(1.), puff_at(puffs[0], vec3f(0.))), 0.); }}");
        let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
}
