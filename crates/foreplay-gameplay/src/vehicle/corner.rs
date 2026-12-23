//! What happens to one corner of a car after it left the factory: a tyre that
//! leaks, is torn to shreds and comes off, the rim it leaves behind, which
//! grinds away and breaks, and a suspension that tires and is knocked crooked.
//!
//! A sharp edge (kerb, pothole, rock) is an energy budget. The wheel meets it
//! with `1/2 m v^2` along the line from edge to hub. The air in the tyre takes
//! what it can before the sidewall is squeezed flat; the rest goes into the
//! rim, and through it into the arms.
//!
//! The spring rate of a tyre against its pressure is that of ordinary road
//! tyres (some 200 kN/m when filled). The force at which a rim gives, and the
//! rates at which rubber, metal and dampers wear, are our estimates: a kerb of
//! 15 cm taken square is harmless at a crawl, cuts the tyre at 30 km/h and
//! wrecks the rim at motorway speed; a flat tyre lasts a kilometre or so.

use super::tyre::Size;

/// Stiffness of a filled tyre (N/m), and its squash under the car at rest (m).
const TYRE_RATE: f32 = 200_000.0;
const AT_REST: f32 = 0.02;
/// Force at which a rim gives (N).
const RIM_YIELDS: f32 = 60_000.0;
/// Out of round by this much, a rim comes apart (m).
const RIM_BREAKS: f32 = 0.09;
/// Rim that can be ground away before the spokes are on the road (m).
pub const RIM_FLANGE: f32 = 0.030;
/// Rim ground off per joule of scrubbing on a hard road (m/J).
const GRIND: f32 = 2.0e-7;
/// Joules into the stops and dampers that tire them out.
const TIRED: f32 = 90_000.0;

/// One corner's wear and damage. Everything is zero, or one, on a new car.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Corner {
    /// Radius of the rim the tyre sits on (m).
    pub rim_m: f32,
    /// Air the tyre loses (bar/s).
    pub leak: f32,
    /// What is left of the tyre round the rim, 1..0; at 0 it has come off.
    pub carcass: f32,
    /// How far the rim is out of round, and how much of it is ground away (m).
    pub bent_m: f32,
    pub ground_m: f32,
    /// Knocked out of line (rad): nose of the wheel to the right, top of it to the left.
    pub toe: f32,
    pub camber: f32,
    /// What the damper still does, 1..0.
    pub damper: f32,
    /// How far the spring has settled (m); broken, it carries half.
    pub sag_m: f32,
    pub spring_broken: bool,
    /// Play in the bushings and joints (rad).
    pub play: f32,
    /// The wheel is past holding on.
    pub lost: bool,
    /// Seconds until the same edge may strike again.
    ready: f32,
}

/// What an edge did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Strike {
    /// All the energy, and what reached the metal (J).
    pub joules: f32,
    pub metal: f32,
    /// Speed the wheel is thrown up with (m/s).
    pub up: f32,
    pub burst: bool,
}

impl Corner {
    #[must_use]
    pub fn new(rim_m: f32) -> Self {
        Self {
            rim_m,
            leak: 0.0,
            carcass: 1.0,
            bent_m: 0.0,
            ground_m: 0.0,
            toe: 0.0,
            camber: 0.0,
            damper: 1.0,
            sag_m: 0.0,
            spring_broken: false,
            play: 0.0,
            lost: false,
            ready: 0.0,
        }
    }

    /// No tyre left: the car stands on the rim.
    #[must_use]
    pub fn bare(&self) -> bool {
        self.carcass <= 0.0
    }

    /// Rubber between tread and rim (m).
    fn sidewall(&self, size: &Size) -> f32 {
        (size.radius_m - self.rim_m).max(0.02)
    }

    /// Stiffness against a filled tyre.
    fn firm(size: &Size, bar: f32) -> f32 {
        (bar + 0.12) / (size.fill_bar + 0.12)
    }

    /// How much nearer the hub is to the road than on a sound, filled tyre (m).
    #[must_use]
    pub fn drop(&self, size: &Size, bar: f32, spin: f32) -> f32 {
        let wall = self.sidewall(size);
        let wobble = (self.bent_m.min(0.03) * 0.5) * spin.cos();
        if self.bare() {
            return wall + self.ground_m + wobble;
        }
        let squash = (AT_REST / Self::firm(size, bar)).min(0.85 * wall);
        (squash - AT_REST).max(-0.01) + wobble
    }

    /// Grip against a sound tyre at the same place.
    #[must_use]
    pub fn grip(&self, hard: f32) -> f32 {
        // steel on asphalt slides; in soft ground a rim digs in
        if self.bare() {
            0.75 - 0.40 * hard
        } else {
            1.0 - 0.12 * (1.0 - self.carcass)
        }
    }

    /// The wheel runs into a sharp edge `high` metres above its road, at `speed`, with `mass`
    /// going up and down with it. `side` is 1 on the left, -1 on the right.
    pub fn strike(
        &mut self,
        size: &Size,
        bar: f32,
        high: f32,
        speed: f32,
        mass: f32,
        side: f32,
    ) -> Strike {
        let speed = speed.abs();
        if self.ready > 0.0 || high < 0.02 || speed < 1.0 {
            return Strike::default();
        }
        self.ready = 0.15;
        let r = size.radius_m;
        // the edge meets the tyre this far round from its lowest point
        let down = ((r - high) / r).clamp(0.05, 1.0);
        let into = speed * (1.0 - down * down).sqrt();
        let joules = 0.5 * mass * into * into;
        let up = into * down;
        let wall = if self.bare() {
            0.004
        } else {
            (0.8 * self.sidewall(size) - AT_REST).max(0.01)
        };
        let rate = if self.bare() {
            2.0e6
        } else {
            TYRE_RATE * Self::firm(size, bar).max(0.1)
        };
        let spare = 0.5 * rate * wall * wall;
        // an edge lower than the sidewall just disappears into it
        let metal = if high <= wall {
            0.0
        } else {
            (joules - spare).max(0.0) * (1.0 - wall / high)
        };
        if metal < 40.0 {
            return Strike {
                joules,
                metal,
                up,
                burst: false,
            };
        }
        self.bent_m += metal / RIM_YIELDS;
        // pinched between edge and rim: a slow leak, or a cut
        let burst = !self.bare() && metal > 220.0;
        if !self.bare() {
            self.leak = self.leak.max(0.004 + 0.0002 * metal);
        }
        // the arms are pushed back: that wheel turns out, and leans in at the top
        let knock = (metal * 2.0e-5).min(0.12);
        self.toe -= side * knock;
        self.camber -= side * 0.6 * knock;
        (self.toe, self.camber) = (self.toe.clamp(-0.30, 0.30), self.camber.clamp(-0.25, 0.25));
        self.play = (self.play + metal * 1.5e-6).min(0.02);
        self.tire(metal);
        self.lost |= self.bent_m > RIM_BREAKS;
        Strike {
            joules,
            metal,
            up,
            burst,
        }
    }

    /// May an edge strike again yet?
    #[must_use]
    pub fn ready(&self) -> bool {
        self.ready <= 0.0
    }

    /// Pushed in along its axle with `push` newton seconds.
    pub fn bend(&mut self, push: f32, side: f32) {
        let knock = 1.4e-5 * push;
        self.camber = (self.camber - side * knock).clamp(-0.25, 0.25);
        self.toe = (self.toe - side * 0.4 * knock).clamp(-0.30, 0.30);
        self.bent_m += 4.0e-6 * push;
    }

    /// Work done on stops and damper (J).
    fn tire(&mut self, joules: f32) {
        self.damper = (self.damper - joules / TIRED).max(0.15);
        self.sag_m = (self.sag_m + 0.03 * joules / TIRED).min(0.05);
        self.play = (self.play + 0.004 * joules / TIRED).min(0.02);
    }

    /// The damper swallows a jolt at `speed` with `rate` (N s/m). Ordinary road is free; hard
    /// strokes heat the oil and tire seals, spring and bushings.
    pub fn stroke(&mut self, rate: f32, speed: f32, dt: f32) {
        let hard = (speed.abs() - 0.35).max(0.0);
        if hard > 0.0 {
            self.tire(rate * hard * hard * dt);
        }
    }

    /// The suspension hits its stop, `deep` metres into the rubber with `force`, still going at `speed`.
    pub fn bottom_out(&mut self, deep: f32, force: f32, speed: f32, dt: f32) {
        let joules = force * speed.max(0.0) * dt;
        self.tire(joules);
        // landing from a storey up
        if deep > 0.07 && !self.spring_broken {
            self.spring_broken = true;
            self.sag_m += 0.03;
        }
        if deep > 0.05 {
            self.camber -= self.camber.signum() * joules * 1.0e-6;
        }
    }

    /// One tick on the road. `slip_w` is what the contact rubs away (W), `load` what it carries.
    /// Returns true in the tick in which the tyre comes off.
    pub fn roll(
        &mut self,
        flat: bool,
        speed: f32,
        slip_w: f32,
        load: f32,
        hard: f32,
        dt: f32,
    ) -> bool {
        self.ready = (self.ready - dt).max(0.0);
        let far = speed.abs() * dt;
        if self.bare() {
            // it scrubs a little even when it only rolls
            let work = (slip_w * dt + 0.02 * load * far) * (0.1 + 0.9 * hard);
            self.ground_m += work * GRIND;
            self.lost |= self.ground_m > RIM_FLANGE;
            return false;
        }
        if flat {
            // it flaps and folds at every turn, the faster the worse
            self.carcass -= far / 1500.0 * (0.4 + (speed / 14.0).powi(2)) + slip_w * dt / 1.5e6;
            return self.carcass <= 0.0;
        }
        false
    }

    /// How hard metal is scraping, 0..1: sparks.
    #[must_use]
    pub fn sparks(&self, speed: f32, slip_mps: f32, hard: f32) -> f32 {
        if !self.bare() || hard < 0.3 {
            return 0.0;
        }
        ((speed.abs() - 1.0).max(0.0) / 30.0 + slip_mps.abs() / 8.0).min(1.0) * hard
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: Size = Size {
        radius_m: 0.32,
        width_m: 0.21,
        mass_kg: 9.0,
        fill_bar: 2.3,
    };

    fn curb(kmh: f32, high: f32, bar: f32) -> (Corner, Strike) {
        let mut c = Corner::new(0.20);
        let s = c.strike(&SIZE, bar, high, kmh / 3.6, 40.0, 1.0);
        (c, s)
    }

    #[test]
    fn a_kerb_does_nothing_at_a_crawl_cuts_the_tyre_in_town_and_wrecks_the_wheel_at_speed() {
        for v in [8.0, 15.0, 22.0, 30.0, 40.0, 60.0, 80.0, 100.0] {
            let (c, s) = curb(v, 0.15, 2.3);
            println!(
                "{v} km/h: {:.0} J, {:.0} J in the metal, burst {}, leak {:.3}, bent {:.0} mm, toe {:.2} deg, lost {}",
                s.joules,
                s.metal,
                s.burst,
                c.leak,
                c.bent_m * 1e3,
                c.toe.to_degrees(),
                c.lost
            );
        }
        let (c, s) = curb(12.0, 0.15, 2.3);
        assert!(s.metal == 0.0 && c.leak == 0.0 && c.toe == 0.0, "{s:?}");
        let (c, s) = curb(40.0, 0.15, 2.3);
        assert!(s.burst && !c.lost && c.bent_m > 0.003, "{s:?} {c:?}");
        let (c, _) = curb(110.0, 0.15, 2.3);
        assert!(c.lost, "{c:?}");
        // a low lip vanishes in a full tyre, and a soft one is pinched sooner
        assert_eq!(curb(100.0, 0.03, 2.3).1.metal, 0.0);
        assert!(curb(24.0, 0.12, 0.6).1.metal > curb(24.0, 0.12, 2.3).1.metal + 50.0);
    }

    #[test]
    fn a_flat_tyre_comes_off_and_the_rim_grinds_away() {
        let mut c = Corner::new(0.20);
        let dt = 1.0 / 120.0;
        let (mut off, mut end) = (0.0, 0.0);
        for n in 0..200_000 {
            let far = n as f32 * dt * 14.0;
            if c.roll(true, 14.0, 0.0, 4000.0, 1.0, dt) {
                off = far;
                assert!(c.drop(&SIZE, 0.0, 1.57) > 0.11);
            }
            if c.lost {
                end = far;
                break;
            }
        }
        println!("tyre off after {off:.0} m, wheel gone after {end:.0} m");
        assert!((400.0..3000.0).contains(&off) && (off + 500.0..8000.0).contains(&end));
        assert!(c.sparks(14.0, 0.0, 1.0) > 0.3);
    }
}
