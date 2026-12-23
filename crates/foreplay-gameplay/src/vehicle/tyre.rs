//! Tyres that heat, wear, flat-spot, change pressure, smoke and burst.
//!
//! The force is one curve over the combined slip, so a tyre that spins or
//! locks has little left to hold the car sideways: burnouts step out and power
//! slides come from the tyre itself. Friction work turns into heat, shared
//! between rubber and road by how long each touches the other; heat moves the
//! grip, the air pressure and the wear. The tread is kept in
//! [`SECTORS`] pieces round the wheel, so a locked wheel grinds one flat.
//!
//! Published numbers: rubber and road properties, air cooling and flash heat
//! after Mavros, "A thermo-frictional tyre model including the effect of flash
//! temperature" (Loughborough); hot-tread fade after the drifting tests in
//! arXiv 2407.12989; aquaplaning speed after Horne. The wear rate and the
//! smoke point are our estimates, set so that ordinary driving loses tens of
//! milligrams a kilometre and a full burnout eats a tyre in minutes.

use crate::math::smoothstep;
use std::f32::consts::{PI, TAU};

/// Pieces the tread is kept in, round the wheel.
pub const SECTORS: usize = 24;
/// Rubber: density (kg/m³), heat capacity (J/kg·K), conductivity (W/m·K).
const RHO: f32 = 1100.0;
const HEAT: f32 = 1765.0;
const CONDUCT: f32 = 0.30;
/// Thermal effusivity (J/m²·K·√s) of rubber and of asphalt.
const E_RUBBER: f32 = 740.0;
const E_ROAD: f32 = 1276.0;
/// Depth of the skin that is as hot as the surface, and of the rubber under it (m).
const SKIN: f32 = 0.0015;
const UNDER: f32 = 0.005;
/// Rubber lost per joule of sliding on a cool tyre (kg/J).
const ABRASION: f32 = 3.5e-8;
/// Rubber breaks down rather than getting hotter than this (°C).
const HOTTEST: f32 = 320.0;
/// Below the tread: how far into the cords a tyre lasts (m).
const CORDS: f32 = 0.0015;
/// Air pressure of the day (bar).
const ATM: f32 = 1.013;

/// What the tread is made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Compound {
    pub name: &'static str,
    /// The tread works best between these temperatures (°C).
    pub window_c: [f32; 2],
    /// Share of the grip that is left at 0 °C.
    pub cold: f32,
    /// Grip lost per °C above the window.
    pub fade: f32,
    /// Slip ratio and slip angle (rad) of the most grip.
    pub peak: [f32; 2],
    /// Share of the grip that is left in a full slide on a hard road.
    pub slide: f32,
    /// Wear against a road tyre.
    pub wear: f32,
    /// Depth of a new tread (m), and the share of it that is groove.
    pub tread_m: f32,
    pub groove: f32,
}

pub const ROAD: Compound = Compound { name: "road", window_c: [30.0, 95.0], cold: 0.92, fade: 0.0040, peak: [0.11, 0.165], slide: 0.80, wear: 1.0, tread_m: 0.0075, groove: 1.0 };
pub const SPORT: Compound = Compound { name: "sport", window_c: [40.0, 105.0], cold: 0.87, fade: 0.0036, peak: [0.10, 0.145], slide: 0.78, wear: 1.8, tread_m: 0.0065, groove: 0.7 };
pub const SLICK: Compound = Compound { name: "slick", window_c: [75.0, 115.0], cold: 0.70, fade: 0.0040, peak: [0.09, 0.12], slide: 0.74, wear: 4.0, tread_m: 0.0040, groove: 0.0 };
pub const ALL_TERRAIN: Compound = Compound { name: "all-terrain", window_c: [20.0, 90.0], cold: 0.94, fade: 0.0042, peak: [0.13, 0.19], slide: 0.84, wear: 0.9, tread_m: 0.0110, groove: 1.3 };

/// Size of a tyre as the solver needs it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Size {
    pub radius_m: f32,
    pub width_m: f32,
    pub mass_kg: f32,
    /// Pressure it is meant to be filled to, cold (bar).
    pub fill_bar: f32,
}

impl Size {
    /// A tyre of this radius and width, of ordinary weight.
    #[must_use]
    pub fn of(radius_m: f32, width_m: f32, fill_bar: f32) -> Self {
        Self { radius_m, width_m, mass_kg: 105.0 * radius_m * width_m, fill_bar }
    }
    /// Tread area (m²).
    fn area(&self) -> f32 {
        TAU * self.radius_m * self.width_m
    }
}

/// What one tyre did in a tick.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Work {
    /// Friction power in the contact (W).
    pub slip_w: f32,
    /// Power lost to rolling (W).
    pub rolling_w: f32,
    /// Contact patch (m²).
    pub patch_m2: f32,
    /// Tread speed `omega * r`, and the hub's speed over the ground (m/s).
    pub roll_mps: f32,
    pub ground_mps: f32,
    /// Wheel angle (rad).
    pub spin: f32,
    /// How much of the ground is a hard road, 0..1.
    pub hard: f32,
    pub water_m: f32,
    pub air_c: f32,
    /// How far the wheel leans (rad): it wears on that edge.
    pub lean: f32,
}

/// One tyre's live state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tyre {
    pub compound: Compound,
    /// Surface and body temperature (°C).
    pub tread_c: f32,
    pub core_c: f32,
    /// How much hotter the rubber in the contact is right now (°C).
    pub flash_c: f32,
    /// Filled to this when cold (bar, over the air outside).
    pub cold_bar: f32,
    /// Tread left round the wheel (m); below 0 the cords show.
    pub tread_m: [f32; SECTORS],
    /// 0..1 tyre smoke, and how black a mark it draws.
    pub smoke: f32,
    pub mark: f32,
    /// Rubber lost since it was fitted (kg).
    pub lost_kg: f32,
    pub burst: bool,
    /// Seconds the same rubber has been on the road.
    still: f32,
}

impl Tyre {
    #[must_use]
    pub fn new(compound: Compound, cold_bar: f32, air_c: f32) -> Self {
        Self { compound, tread_c: air_c, core_c: air_c, flash_c: 0.0, cold_bar, tread_m: [compound.tread_m; SECTORS], smoke: 0.0, mark: 0.0, lost_kg: 0.0, burst: false, still: 0.0 }
    }

    /// Pressure now (bar): the air inside warms with the tyre.
    #[must_use]
    pub fn pressure_bar(&self) -> f32 {
        if self.burst {
            return 0.0;
        }
        (self.cold_bar + ATM) * (self.core_c + 273.15) / 293.15 - ATM
    }

    /// Mean tread left (m).
    #[must_use]
    pub fn tread_left(&self) -> f32 {
        self.tread_m.iter().sum::<f32>() / SECTORS as f32
    }

    /// Depth of the worst flat spot (m).
    #[must_use]
    pub fn flat_spot(&self) -> f32 {
        self.tread_left() - self.tread_m.iter().copied().fold(f32::MAX, f32::min)
    }

    /// Weights of the sectors on the road while the wheel turns by `turn` at `spin`.
    fn touching(spin: f32, turn: f32, half: f32) -> [f32; SECTORS] {
        let half = (half + 0.5 * turn.abs()).max(0.75 * TAU / SECTORS as f32);
        if half >= PI {
            return [1.0 / SECTORS as f32; SECTORS];
        }
        let mut w = std::array::from_fn(|k| {
            let d = (k as f32 * TAU / SECTORS as f32 - spin + PI).rem_euclid(TAU) - PI;
            (1.0 - (d / half).powi(2)).max(0.0)
        });
        let sum: f32 = w.iter().sum();
        w.iter_mut().for_each(|x| *x /= sum);
        w
    }

    /// How much nearer the hub is to the road than on a new tyre (m).
    #[must_use]
    pub fn sag(&self, spin: f32, turn: f32) -> f32 {
        let w = Self::touching(spin, turn, 0.0);
        let left: f32 = w.iter().zip(&self.tread_m).map(|(a, b)| a * b).sum();
        self.compound.tread_m - left
    }

    /// Grip against a tyre at its best. `hard` is how much of the ground is a road.
    #[must_use]
    pub fn grip(&self, size: &Size, hard: f32, speed: f32, water_m: f32) -> f32 {
        let c = &self.compound;
        let t = self.tread_c + 0.15 * self.flash_c;
        let heat = if t < c.window_c[0] {
            1.0 - (1.0 - c.cold) * ((c.window_c[0] - t) / c.window_c[0]).min(1.5).powf(1.5)
        } else {
            (1.0 - c.fade * (t - c.window_c[1]).max(0.0)).max(0.70)
        };
        let bar = self.pressure_bar();
        // filled to its number it is right when warm
        let right = (size.fill_bar + ATM) * 1.08 - ATM;
        let air = 1.0 - (0.15 * (bar / right - 1.0).powi(2)).min(0.2);
        let left = self.tread_left();
        let bald = if left > 0.0005 { 1.0 } else { 0.8 };
        let mut g = 1.0 + (heat * air * bald - 1.0) * hard;
        // the water has to get out of the way: through the grooves, or not at all
        let drains = 0.0005 + 0.30 * c.groove * left.max(0.0);
        if water_m > drains && bar > 0.0 {
            let floats = 1.767 * (bar * 100.0).sqrt();
            g *= 1.0 - 0.85 * hard * smoothstep(0.75, 1.1, speed / floats) * smoothstep(drains, 3.0 * drains, water_m);
        }
        if self.burst { g * 0.5 } else { g }
    }

    /// Contact patch and rolling drag against a tyre filled to its number.
    #[must_use]
    pub fn softness(&self, size: &Size) -> f32 {
        ((size.fill_bar + 0.3) / (self.pressure_bar() + 0.3)).clamp(0.7, 4.0)
    }

    /// One tick of heat and wear. True when it bursts.
    pub fn step(&mut self, size: &Size, w: &Work, dt: f32) -> bool {
        let long = (w.patch_m2 / size.width_m).max(0.04);
        let roll = w.roll_mps.abs();
        // how long a spot of rubber, and a spot of road, stay in the contact
        self.still = if roll * dt > 0.25 * long { 0.0 } else { (self.still + dt).min(2.0) };
        let rubber_s = (long / roll.max(0.01)).min(self.still.max(dt)).max(1e-4);
        let road_s = (long / w.ground_mps.max(0.01)).clamp(1e-4, 2.0);
        // both faces are equally hot, which settles who takes how much
        let (a, b) = (E_RUBBER / rubber_s.sqrt(), E_ROAD / road_s.sqrt());
        let wet = (w.water_m / 0.001).min(1.0);
        let share = a / (a + b) * (0.15 + 0.85 * w.hard) * (1.0 - 0.6 * wet);
        let into = share * w.slip_w;
        let flash = 2.0 / PI.sqrt() * into / w.patch_m2.max(1e-3) * rubber_s.sqrt() / E_RUBBER;
        self.flash_c = flash.min((HOTTEST - self.tread_c).max(0.0));

        let area = size.area();
        let c_skin = RHO * area * SKIN * HEAT;
        let c_core = (size.mass_kg * HEAT - c_skin).max(c_skin);
        let wind = w.ground_mps.max(0.3 * roll);
        let through = CONDUCT * area / UNDER;
        let cool = (5.0 + 7.0 * wind) * area * (1.0 + 5.0 * wet)
            + if w.patch_m2 > 0.0 { 1.13 * E_RUBBER * E_ROAD / (E_RUBBER + E_ROAD) / rubber_s.max(0.002).sqrt() * w.patch_m2 * w.hard } else { 0.0 };
        let inner = through * (self.tread_c - self.core_c);
        self.tread_c += (into - inner - cool * (self.tread_c - w.air_c)) / c_skin * dt;
        self.tread_c = self.tread_c.min(HOTTEST);
        self.core_c += (inner + w.rolling_w - (5.0 + 2.0 * wind) * 0.5 * area * (self.core_c - w.air_c)) / c_core * dt;

        // ---- wear
        let hot = self.tread_c + self.flash_c;
        let rate = ABRASION * self.compound.wear * (1.0 + ((hot - 60.0).max(0.0) / 60.0).powi(2)).min(25.0) * (0.2 + 0.8 * w.hard) * (1.0 - 0.7 * wet) * (1.0 + 10.0 * w.lean.abs());
        let lost = rate * w.slip_w * dt;
        if lost > 0.0 && !self.burst {
            self.lost_kg += lost;
            let per = lost / (RHO * area / SECTORS as f32);
            let on = Self::touching(w.spin, w.roll_mps / size.radius_m * dt, 0.5 * long / size.radius_m);
            for (t, k) in self.tread_m.iter_mut().zip(on) {
                *t -= per * k;
            }
        }

        // ---- what can be seen
        let dry = w.hard * (1.0 - wet);
        let smoke = smoothstep(130.0, 260.0, hot) * smoothstep(1500.0, 25_000.0, w.slip_w) * dry;
        self.smoke += (smoke - self.smoke) * (dt * if smoke > self.smoke { 14.0 } else { 5.0 }).min(1.0);
        let per_m2 = w.slip_w / (size.width_m * w.ground_mps.max(0.5));
        self.mark = if per_m2 > 300.0 { (1.0 - (-per_m2 / 4000.0).exp()) * dry } else { 0.0 };

        let gone = self.tread_m.iter().any(|t| *t < -CORDS);
        let bursts = gone && !self.burst;
        self.burst |= gone;
        bursts
    }
}

/// Shape of the grip over slip: 1 at slip 1, `slide` far past it.
fn curve(rho: f32, slide: f32) -> f32 {
    let x = 1.64 * rho;
    let s = (1.45 * (x + 0.3 * (x - x.atan())).atan()).sin();
    // the plain curve ends at 0.76
    if rho > 1.0 { 1.0 - (1.0 - s) * (1.0 - slide) / 0.24 } else { s }
}

/// Force of a tyre rolling at `roll` while its hub moves at `v` (forward,
/// side), with `most` grip in each direction. Returns the force and how far
/// into the slip it is (1 = most grip).
#[must_use]
pub fn force(roll: f32, v: [f32; 2], most: [f32; 2], peak: [f32; 2], slide: f32) -> ([f32; 2], f32) {
    let slip = [roll - v[0], -v[1]];
    let over = roll.abs().max(v[0].abs()).max(1.0);
    let s = [slip[0] / over / peak[0], slip[1] / over / peak[1]];
    let rho = s[0].hypot(s[1]);
    if rho < 1e-6 {
        return ([0.0; 2], 0.0);
    }
    // gripping rubber stretches along its own stiffness; sliding rubber
    // pulls straight against the slide
    let t = smoothstep(1.0, 3.0, rho);
    let speed = slip[0].hypot(slip[1]);
    let d = [0, 1].map(|k| (1.0 - t) * s[k] / rho + t * slip[k] / speed);
    let len = d[0].hypot(d[1]).max(1e-6);
    let f = curve(rho, slide) / len;
    ([most[0] * f * d[0], most[1] * f * d[1]], rho)
}

/// Wheel speed after a tick under drive torque, brake torque and the tyre's
/// own pull: solved for the end of the tick, so it neither rings nor
/// overshoots however stiff the tyre is.
#[must_use]
pub fn solve_spin(omega: f32, drive: f32, brake: f32, inertia: f32, r: f32, dt: f32, pull: impl Fn(f32) -> f32) -> f32 {
    let k = dt / inertia;
    let free = |w: f32| omega + k * (drive - r * pull(w));
    let at_rest = free(0.0);
    if at_rest.abs() <= k * brake {
        return 0.0;
    }
    let sign = at_rest.signum();
    // between standing and as fast as torque alone could turn it
    let (mut lo, mut hi) = (0.0f32, at_rest.abs() + k * r * pull(0.0).abs() * 2.0 + omega.abs() + 1.0);
    for _ in 0..22 {
        let mid = 0.5 * (lo + hi);
        if mid < sign * free(sign * mid) - k * brake {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    sign * 0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: Size = Size { radius_m: 0.33, width_m: 0.225, mass_kg: 9.5, fill_bar: 2.3 };
    const DT: f32 = 1.0 / 120.0;

    fn cruise(t: &mut Tyre, v: f32, secs: f32, slip_w: f32, water_m: f32) {
        let mut spin = 0.0f32;
        for _ in 0..(secs / DT) as usize {
            spin = (spin + v / SIZE.radius_m * DT).rem_euclid(TAU);
            t.step(&SIZE, &Work { slip_w, rolling_w: 0.012 * 3600.0 * v, patch_m2: 0.018, roll_mps: v, ground_mps: v, spin, hard: 1.0, lean: 0.0, water_m, air_c: 20.0 }, DT);
        }
    }

    #[test]
    fn a_motorway_warms_a_tyre_and_its_air_and_hardly_wears_it() {
        let mut t = Tyre::new(ROAD, 2.3, 20.0);
        // an hour; 40 N of slip drag at 1 % slip is about 12 W
        cruise(&mut t, 30.0, 3600.0, 12.0, 0.0);
        assert!((30.0..60.0).contains(&t.core_c), "{}", t.core_c);
        assert!((2.4..2.75).contains(&t.pressure_bar()), "{}", t.pressure_bar());
        let mg_km = t.lost_kg * 1e6 / 108.0;
        assert!((5.0..100.0).contains(&mg_km), "{mg_km} mg/km");
        assert!(t.smoke == 0.0 && t.flat_spot() < 1e-5);
    }

    #[test]
    fn rain_cools_and_a_worn_tyre_floats_first() {
        let mut t = Tyre::new(ROAD, 2.3, 20.0);
        t.tread_c = 90.0;
        let mut dry = t;
        cruise(&mut t, 20.0, 5.0, 0.0, 0.001);
        cruise(&mut dry, 20.0, 5.0, 0.0, 0.0);
        assert!(t.tread_c < dry.tread_c - 5.0, "{} {}", t.tread_c, dry.tread_c);
        let new = Tyre::new(ROAD, 2.3, 20.0);
        let mut worn = new;
        worn.tread_m = [0.0016; SECTORS];
        let g = |t: &Tyre, v: f32| t.grip(&SIZE, 1.0, v, 0.0025);
        assert!((g(&new, 30.0) - g(&new, 10.0)).abs() < 1e-6);
        assert!(g(&worn, 30.0) < 0.6 * g(&worn, 10.0), "{}", g(&worn, 30.0));
    }

    #[test]
    fn a_spinning_or_locked_tyre_does_not_hold_the_car_sideways() {
        let side = |roll: f32| force(roll, [10.0, 0.8], [3000.0; 2], [0.1, 0.15], 0.8).0[1].abs();
        assert!(side(10.0) > 1900.0, "{}", side(10.0));
        assert!(side(25.0) < 250.0, "{}", side(25.0));
        assert!(side(0.0) < 300.0, "{}", side(0.0));
        // and the pull is never more than there is grip
        for r in 0..40 {
            for y in 0..20 {
                let (f, _) = force(r as f32, [12.0, y as f32], [3000.0; 2], [0.1, 0.15], 0.8);
                assert!(f[0].hypot(f[1]) <= 3001.0);
            }
        }
    }

    #[test]
    fn a_wheel_settles_at_any_speed_without_ringing() {
        for v in [0.0f32, 0.5, 3.0, 30.0] {
            let pull = |w: f32| force(w * 0.33, [v, 0.0], [3500.0; 2], [0.1, 0.15], 0.8).0[0];
            let mut w = v / 0.33;
            let mut seen = vec![];
            for _ in 0..60 {
                w = solve_spin(w, 400.0, 0.0, 1.4, 0.33, DT, pull);
                seen.push(w);
            }
            assert!((pull(w) * 0.33 - 400.0).abs() < 8.0, "{v}: {}", pull(w) * 0.33);
            assert!(seen.windows(2).all(|x| x[1] >= x[0] - 1e-3), "{v}: {seen:?}");
        }
        assert_eq!(solve_spin(5.0, 0.0, 9000.0, 1.4, 0.33, DT, |_| 0.0), 0.0);
    }
}
