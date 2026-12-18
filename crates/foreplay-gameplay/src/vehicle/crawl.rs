//! Crawler drivetrain and body grime (xtricky-driving-integration §3.4/§3.5).
//!
//! Off-road cars get a part-time transfer case with a 2.72:1 low range and a
//! crawl governor (the pedal asks for a walking speed and the governor holds
//! it, uphill and down), selectable lockers (an open axle only drives as hard
//! as its lighter wheel can grip), a sway-bar disconnect for articulation,
//! asymmetric bump / rebound damping, tyre pressure (aired down for rock and
//! sand: a longer, softer contact patch), and a winch. Every car carries a
//! mud coat that builds in wet ground, dries over time and washes off in deep
//! water, and wet tyres that stay slippery on rock for a while after a ford.

use bevy_math::Vec3;

/// Transfer-case low range.
pub const LOW_RANGE: f32 = 2.72;
/// Road and aired-down tyre pressure (bar).
pub const PRESSURE_ROAD: f32 = 2.2;
pub const PRESSURE_AIRED: f32 = 1.0;
/// Winch line pull limit (N) and reel speed (m/s).
pub const WINCH_MAX_N: f32 = 18_000.0;
pub const WINCH_REEL: f32 = 0.35;

/// Live state of the crawler hardware.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crawl {
    /// Has a transfer case, lockers and a winch (off-road family).
    pub capable: bool,
    pub low_range: bool,
    /// Engage / leave low range by itself on rough ground.
    pub auto: bool,
    /// Front, rear lockers engaged.
    pub lockers: [bool; 2],
    /// Sway bars: 1 connected .. 0 disconnected (smoothed).
    pub sway: f32,
    /// Live tyre pressure (bar): a central inflation system follows the range.
    pub pressure_bar: f32,
    /// Auto-engage integrator (s): rough ground counts up, smooth down.
    pub need: f32,
    /// Crawl governor target speed (m/s) this tick (0 when off).
    pub governor: f32,
    /// Seconds a front wheel has been unloaded (front locker auto-engage).
    pub lifted: f32,
}

impl Crawl {
    #[must_use]
    pub fn new(capable: bool) -> Self {
        Self { capable, low_range: false, auto: true, lockers: [false; 2], sway: 1.0, pressure_bar: PRESSURE_ROAD, need: 0.0, governor: 0.0, lifted: 0.0 }
    }

    /// Gear multiplier of the transfer case.
    #[must_use]
    pub fn range(&self) -> f32 {
        if self.low_range { LOW_RANGE } else { 1.0 }
    }

    /// Toggle low range by hand (turns the automatic choice off).
    pub fn toggle_low(&mut self) {
        if self.capable {
            self.low_range = !self.low_range;
            self.auto = false;
            self.need = 0.0;
        }
    }

    /// Anti-roll stiffness as a fraction of the spring rate.
    #[must_use]
    pub fn anti_roll(&self) -> f32 {
        0.6 * (0.15 + 0.85 * self.sway)
    }

    /// Damper multiplier: in crawl mode the adaptive dampers go soft in bump
/// and firm in rebound (the tyre follows the rock, the body stays calm).
    #[must_use]
    pub fn damping(&self, xdot: f32) -> f32 {
        if !self.capable || !self.low_range {
            1.0
        } else if xdot > 0.0 {
            0.85
        } else {
            1.2
        }
    }

    /// Contact patch growth from airing down.
    #[must_use]
    pub fn area_scale(&self) -> f32 {
        (PRESSURE_ROAD / self.pressure_bar).clamp(1.0, 2.2)
    }

    /// Grip from the longer, conforming patch (rock, sand, mud).
    #[must_use]
    pub fn grip_scale(&self, hard_road: f32) -> f32 {
        let aired = (PRESSURE_ROAD - self.pressure_bar) / (PRESSURE_ROAD - PRESSURE_AIRED);
        1.0 + 0.14 * aired * (1.0 - hard_road)
    }

    /// Crawl governor: the pedal asks for a speed (0.25 .. 3 m/s), the
    /// governor meters throttle to hold it, eases off when the driven wheels
    /// spin (`slip` = mean |slip ratio|) and brakes against gravity when the
    /// car runs ahead (hill descent). Returns (drive, brake).
    pub fn govern(&mut self, pedal: f32, brake: f32, speed: f32, slip: f32) -> (f32, f32) {
        if !self.low_range {
            self.governor = 0.0;
            return (pedal, brake);
        }
        let target = if pedal > 0.02 { 0.25 + 2.8 * pedal } else { 0.0 };
        self.governor = target;
        let err = target - speed;
        let tc = (1.0 - (slip - 0.12).max(0.0) * 1.4).clamp(0.25, 1.0);
        let drive = if target > 0.0 { (0.3 + err * 0.9).clamp(0.0, 1.0) * tc } else { 0.0 };
        let over = speed - target - 0.15;
        let hold = if over > 0.0 { (over * 1.5).clamp(0.0, 0.9) } else if target == 0.0 { 0.25 } else { 0.0 };
        (drive, brake.max(hold))
    }

    /// Per tick bookkeeping: pressure, sway bars, lockers and auto range.
    /// `rough` is 0..1 (rock, mud, water, steep or an edge under a wheel).
    /// `stuck` = the driver is on the throttle, the car is not moving and the
    /// wheels spin: the terrain system drops into low range.
    pub fn update(&mut self, dt: f32, speed: f32, rough: f32, front_unloaded: bool, occupied: bool, stuck: bool) {
        if !self.capable {
            return;
        }
        if self.auto && occupied {
            let rough = if stuck { 1.0 } else { rough };
            self.need = if rough > 0.3 && speed < 6.0 { (self.need + dt).min(3.0) } else { (self.need - dt).max(-3.0) };
            if !self.low_range && self.need > 0.8 && speed < 4.0 {
                self.low_range = true;
            } else if self.low_range && self.need < -1.5 {
                self.low_range = false;
            }
        }
        let p_target = if self.low_range { PRESSURE_AIRED } else { PRESSURE_ROAD };
        self.pressure_bar += (p_target - self.pressure_bar).clamp(-0.15 * dt, 0.15 * dt);
        let s_target = if self.low_range { 0.0 } else { 1.0 };
        self.sway += (s_target - self.sway).clamp(-dt, dt);
        self.lifted = if front_unloaded { self.lifted + dt } else { (self.lifted - dt * 0.5).max(0.0) };
        self.lockers[1] = self.low_range;
        self.lockers[0] = self.low_range && (self.lifted > 0.3 || self.lockers[0] && self.lifted > 0.0);
    }
}

/// Open-axle torque split: an open differential sends equal torque to both
/// wheels, so the axle only drives as hard as the wheel with less grip can
/// hold (`cap_*` = static traction torque, N·m). The weaker wheel keeps its
/// half and spins; brake traction control on the spinning side (`tc_brake`,
/// N·m) lets the stronger one carry that much more. In low range the lockers
/// do that job instead.
#[must_use]
pub fn open_split(t_half: f32, cap_self: f32, cap_other: f32, tc_brake: f32) -> f32 {
    if cap_self <= cap_other {
        t_half
    } else {
        t_half.signum() * t_half.abs().min(cap_other + tc_brake)
    }
}

/// A winch line from the front bumper to an anchor (tree, rock).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Winch {
    pub anchor: Vec3,
    /// Paid-out line (m).
    pub len: f32,
    /// Line tension last tick (N).
    pub tension: f32,
    pub reeling: bool,
    prev: f32,
}

impl Winch {
    #[must_use]
    pub fn new(anchor: Vec3, hook: Vec3) -> Self {
        let d = hook.distance(anchor);
        Self { anchor, len: d + 0.3, tension: 0.0, reeling: true, prev: d }
    }

    /// Line force on the hook (world). The motor reels in until it stalls at
    /// its rated pull; the line is a stiff, damped spring that only pulls.
    pub fn force(&mut self, hook: Vec3, dt: f32) -> Vec3 {
        let d = hook.distance(self.anchor);
        let rate = (d - self.prev) / dt;
        self.prev = d;
        let stretch = d - self.len;
        self.tension = if stretch > 0.0 { (stretch * 60_000.0 + rate.max(0.0) * 4000.0).min(WINCH_MAX_N * 1.15) } else { 0.0 };
        if self.reeling && self.tension < WINCH_MAX_N && self.len > 1.2 {
            self.len -= WINCH_REEL * dt;
        }
        if d < 1e-3 {
            return Vec3::ZERO;
        }
        (self.anchor - hook) / d * self.tension
    }
}

/// Mud coat on the body (0 clean .. 1 caked) and how wet it is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Grime {
    pub mud: f32,
    pub wet: f32,
    /// Wet tyres (per wheel, 0..1): slippery on rock until they roll dry.
    pub tyre_wet: [f32; 4],
}

impl Grime {
    /// One wheel's contribution: `mudness` 0..1 of the ground, `moisture`,
    /// slip speed and car speed; deep water washes the coat off.
    pub fn wheel(&mut self, i: usize, dt: f32, mudness: f32, moisture: f32, water: f32, slip: f32, speed: f32, roll: f32) {
        let fling = (slip.abs() + 0.1 * speed).min(2.0);
        let add = mudness * moisture * fling * 0.25 * 0.25 * dt;
        self.mud = (self.mud + add * (1.0 - self.mud)).min(1.0);
        if add > 0.0 {
            self.wet = (self.wet + add * 4.0).min(1.0);
        }
        if water > 0.35 {
            let wash = (0.02 + 0.015 * speed) * 0.25 * dt;
            self.mud = (self.mud - wash).max(0.0);
            self.wet = 1.0;
        }
        if water > 0.02 || moisture > 0.7 {
            self.tyre_wet[i] = 1.0;
        } else {
            self.tyre_wet[i] = (self.tyre_wet[i] - roll.abs() * dt / 120.0).max(0.0);
        }
    }

    /// Drying: wet mud goes dull and lighter; a dry coat flakes off slowly.
    pub fn dry(&mut self, dt: f32) {
        self.wet = (self.wet - dt / 90.0).max(0.0);
        if self.wet < 0.05 {
            self.mud = (self.mud - 0.007 * dt * 0.1).max(0.0);
        }
    }

    /// Body colour multiplier (rgb) and roughness shift for the renderer.
    #[must_use]
    pub fn tint(&self, base: [f32; 3]) -> [f32; 3] {
        let mud = [0.24, 0.19, 0.14];
        let dry = [0.46, 0.39, 0.30];
        let c = [0, 1, 2].map(|k| mud[k] + (dry[k] - mud[k]) * (1.0 - self.wet));
        let a = (self.mud * 0.85).min(0.85);
        [0, 1, 2].map(|k| base[k] * (1.0 - a) + c[k] * a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn governor_holds_walking_speed_and_brakes_downhill() {
        let mut c = Crawl::new(true);
        c.low_range = true;
        let (d, b) = c.govern(0.5, 0.0, 0.2, 0.0);
        assert!(d > 0.9 && b == 0.0);
        let (d, b) = c.govern(0.5, 0.0, 1.65, 0.0);
        assert!(d > 0.2 && d < 0.5 && b == 0.0, "{d} {b}");
        let (d, b) = c.govern(0.2, 0.0, 3.0, 0.0);
        assert!(d == 0.0 && b > 0.5, "{d} {b}");
        let (_, b) = c.govern(0.0, 0.0, 0.0, 0.0);
        assert!(b > 0.0, "idle hold");
    }

    #[test]
    fn open_axle_drives_only_as_hard_as_the_light_wheel() {
        assert_eq!(open_split(800.0, 50.0, 1200.0, 30.0), 800.0);
        assert!((open_split(800.0, 1200.0, 50.0, 30.0) - 80.0).abs() < 1e-3);
        assert!((open_split(800.0, 1200.0, 0.0, 300.0) - 300.0).abs() < 1e-3);
        assert_eq!(open_split(800.0, 1200.0, 1100.0, 30.0), 800.0);
    }

    #[test]
    fn auto_range_engages_on_rough_ground_and_airs_down() {
        let mut c = Crawl::new(true);
        for _ in 0..240 {
            c.update(1.0 / 120.0, 1.0, 1.0, false, true, false);
        }
        assert!(c.low_range && c.lockers[1] && c.sway < 0.2);
        for _ in 0..(120 * 10) {
            c.update(1.0 / 120.0, 1.0, 1.0, false, true, false);
        }
        assert!(c.pressure_bar < 1.1 && c.area_scale() > 2.0);
        for _ in 0..(120 * 6) {
            c.update(1.0 / 120.0, 8.0, 0.0, false, true, false);
        }
        assert!(!c.low_range);
    }

    #[test]
    fn winch_pulls_to_its_rating_and_reels() {
        let mut w = Winch::new(Vec3::new(0.0, 0.0, 20.0), Vec3::ZERO);
        let l0 = w.len;
        let mut f = Vec3::ZERO;
        for _ in 0..600 {
            f = w.force(Vec3::ZERO, 1.0 / 120.0);
        }
        assert!(w.len < l0 && f.z > 0.0 && w.tension <= WINCH_MAX_N * 1.15);
    }

    #[test]
    fn mud_builds_in_wet_ground_and_washes_off() {
        let mut g = Grime::default();
        for _ in 0..(120 * 20) {
            for i in 0..4 {
                g.wheel(i, 1.0 / 120.0, 1.0, 0.9, 0.0, 0.6, 4.0, 4.0);
            }
        }
        assert!(g.mud > 0.4, "{}", g.mud);
        let caked = g.mud;
        for _ in 0..(120 * 20) {
            for i in 0..4 {
                g.wheel(i, 1.0 / 120.0, 0.0, 1.0, 0.6, 0.0, 3.0, 3.0);
            }
        }
        assert!(g.mud < caked * 0.6);
        assert!(g.tyre_wet.iter().all(|&w| w == 1.0));
    }
}
