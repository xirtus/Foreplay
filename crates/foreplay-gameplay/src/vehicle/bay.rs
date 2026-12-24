//! What is under the hood, and what becomes of a car when one piece of it fails.
//!
//! Nothing here is hit points. A crash moves metal; every part watched here gives when the metal
//! round it has moved further than it can take, or when it has come off. Then its own trouble
//! begins: a holed radiator drains, and the engine boils minutes later; without a belt neither
//! water pump nor alternator turns; an engine without oil seizes; brakes without fluid hardly
//! brake; a crushed gearbox keeps one gear; a driveshaft on the road drives nothing; petrol on
//! the road waits for a spark.
//!
//! Heat is a balance: 45 % as much as the shaft gives goes into the water, and the radiator takes
//! it to the air, as far as there is water, a pump, and wind or a fan. Water and iron store it.
//! The amounts of fluid, heat capacity and boiling are ordinary physics; how far a part can be
//! moved, how fast a hole drains and how long an engine lives without oil are our estimates.

use crate::math::hash11;
use bevy_math::Vec3;
use foreplay_crumple::live::{Pattern, Wreck};
use std::sync::Arc;

/// What can go wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Fault {
    /// Holed, or a hose off.
    Radiator,
    Fan,
    /// The belt that turns water pump and alternator.
    Belt,
    /// Crushed: no ignition.
    Battery,
    /// The pack of an electric car.
    Pack,
    /// A holed pan.
    Oil,
    /// Off its mounts, or out of the car.
    Engine,
    /// Air cleaner or its pipes.
    Intake,
    /// Master cylinder, servo or a pipe.
    Brakes,
    FuelTank,
    Gearbox,
    Driveshaft,
    /// The water boils.
    Overheating,
    /// Ran without oil or far too hot, and stopped for good.
    Seized,
    FlatBattery,
    OutOfFuel,
}

impl Fault {
    /// For the driver to read.
    #[must_use]
    pub const fn says(self) -> &'static str {
        match self {
            Self::Radiator => "radiator leaking",
            Self::Fan => "radiator fan broken",
            Self::Belt => "belt off: no water pump, no charge",
            Self::Battery => "battery crushed",
            Self::Pack => "battery pack crushed",
            Self::Oil => "losing oil",
            Self::Engine => "engine off its mounts",
            Self::Intake => "air intake torn",
            Self::Brakes => "losing brake fluid",
            Self::FuelTank => "fuel tank leaking",
            Self::Gearbox => "gearbox stuck in one gear",
            Self::Driveshaft => "driveshaft off",
            Self::Overheating => "engine boiling",
            Self::Seized => "engine seized",
            Self::FlatBattery => "battery flat",
            Self::OutOfFuel => "out of fuel",
        }
    }
}

const ALL: usize = Fault::OutOfFuel as usize + 1;

/// A part, which trouble it stands for, and how far the metal round it may move (m).
#[derive(Clone, Debug)]
struct Watched {
    fault: Fault,
    part: usize,
    gives: f32,
    low: Vec3,
    high: Vec3,
}

fn watch(name: &str) -> Option<(Fault, f32)> {
    let any = |l: &[&str]| l.iter().any(|n| name == *n || name.strip_prefix(n).is_some_and(|r| r.starts_with(' ') && ["left", "right", "front", "rear", "upper", "lower", "top"].contains(&r.trim())));
    Some(match () {
        () if any(&["radiator", "radiator hoses", "coolant hoses", "coolant pipe"]) => (Fault::Radiator, 0.07),
        () if any(&["fan", "radiator fan", "fan housing"]) => (Fault::Fan, 0.12),
        () if any(&["belt", "belts", "fan belt", "alternator", "water pump"]) => (Fault::Belt, 0.14),
        () if any(&["battery", "starter battery"]) => (Fault::Battery, 0.38),
        () if any(&["battery pack"]) => (Fault::Pack, 0.06),
        () if any(&["oil pan", "oil filter", "sump"]) => (Fault::Oil, 0.16),
        () if any(&["engine block", "engine"]) => (Fault::Engine, 0.45),
        () if any(&["air cleaner", "air box"]) => (Fault::Intake, 0.20),
        () if any(&["master cylinders", "brake booster", "brake servo"]) => (Fault::Brakes, 0.18),
        () if any(&["fuel tank"]) => (Fault::FuelTank, 0.12),
        () if any(&["gearbox"]) => (Fault::Gearbox, 0.20),
        () if any(&["propeller shaft", "prop shaft", "drive shaft"]) => (Fault::Driveshaft, 0.25),
        () => return None,
    })
}

/// Fluids when full (l).
const WATER: f32 = 8.0;
const OIL: f32 = 4.5;
const FUEL: f32 = 55.0;
/// Water boils under the cap's pressure (°C).
const BOILS: f32 = 118.0;

/// What the rest of the car tells the engine bay in a tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct Work {
    /// What the shaft gives now, and the most it can (kW).
    pub kw: f32,
    pub most_kw: f32,
    pub rpm: f32,
    /// Speed of the car (m/s), and air outside (°C).
    pub speed: f32,
    pub air_c: f32,
    /// How far the brake pedal is down, 0..1.
    pub pedal: f32,
    /// Somebody has the engine on.
    pub on: bool,
    /// Metal is striking sparks.
    pub sparks: bool,
}

/// The engine bay of a car made of parts, as it is now.
#[derive(Clone, Debug)]
pub struct Bay {
    watched: Arc<[Watched]>,
    pub electric: bool,
    /// Cooled by air alone.
    pub dry: bool,
    failed: [bool; ALL],
    /// What is left, and what runs out (l, l/s).
    pub water: f32,
    pub oil: f32,
    pub fuel: f32,
    pub water_leak: f32,
    pub oil_leak: f32,
    pub fuel_leak: f32,
    /// Brake fluid, battery charge, and wear of the bearings, 0..1.
    pub brake_fluid: f32,
    pub charge: f32,
    pub wear: f32,
    /// Water, or the metal where there is none (°C).
    pub heat: f32,
    /// Seconds since the pack of an electric car was crushed.
    smoulders: f32,
}

impl Bay {
    #[must_use]
    pub fn of(p: &Pattern) -> Self {
        let watched: Vec<Watched> = p
            .parts
            .iter()
            .enumerate()
            .filter_map(|(part, x)| {
                let (fault, gives) = watch(&x.name)?;
                let v = &p.skin.points[x.points.start as usize..x.points.end as usize];
                let (low, high) = v.iter().fold((Vec3::MAX, Vec3::MIN), |(l, h), q| (l.min(*q), h.max(*q)));
                Some(Watched { fault, part, gives, low, high })
            })
            .collect();
        let has = |f: Fault| watched.iter().any(|w| w.fault == f);
        Self {
            electric: has(Fault::Pack) && !has(Fault::Engine),
            dry: !has(Fault::Radiator),
            watched: watched.into(),
            failed: [false; ALL],
            water: WATER,
            oil: OIL,
            fuel: 0.6 * FUEL,
            water_leak: 0.0,
            oil_leak: 0.0,
            fuel_leak: 0.0,
            brake_fluid: 1.0,
            charge: 1.0,
            wear: 0.0,
            heat: 85.0,
            smoulders: 0.0,
        }
    }

    #[must_use]
    pub fn has(&self, f: Fault) -> bool {
        self.failed[f as usize]
    }

    /// All that is wrong.
    pub fn faults(&self) -> impl Iterator<Item = Fault> + '_ {
        use Fault as F;
        [F::Engine, F::Seized, F::Battery, F::FlatBattery, F::OutOfFuel, F::Pack, F::Driveshaft, F::Gearbox, F::Brakes, F::Overheating, F::Oil, F::Radiator, F::Belt, F::Fan, F::FuelTank, F::Intake].into_iter().filter(|f| self.has(*f))
    }

    /// Something breaks, `hard` times as badly as it takes. True if it had not yet.
    fn fail(&mut self, f: Fault, hard: f32) -> bool {
        let hole = (hard - 0.7).clamp(0.05, 1.5);
        match f {
            Fault::Radiator => self.water_leak = self.water_leak.max(0.25 * hole),
            Fault::Oil => self.oil_leak = self.oil_leak.max(0.06 * hole),
            Fault::FuelTank => self.fuel_leak = self.fuel_leak.max(0.20 * hole),
            _ => {}
        }
        !std::mem::replace(&mut self.failed[f as usize], true)
    }

    /// After a crash: what did it cost? New trouble goes to `new`.
    pub(super) fn crashed(&mut self, wreck: &Wreck, mut new: impl FnMut(Fault)) {
        for w in self.watched.clone().iter() {
            let hard = if wreck.aboard(w.part) {
                wreck.moved(0.5 * (w.low + w.high), (0.4 * (w.high - w.low).length()).clamp(0.22, 0.45)) / w.gives
            } else {
                3.0
            };
            if hard > 1.0 && self.fail(w.fault, hard) {
                new(w.fault);
            }
        }
        // an engine that has gone took its belts and its oil along
        if self.has(Fault::Engine) {
            for f in [Fault::Belt, Fault::Oil, Fault::Radiator] {
                self.fail(f, 3.0);
            }
        }
    }

    /// A bullet at `from` (on the drawing) flying along `dir`: it goes through some 0.8 m of car.
    pub(super) fn shot(&mut self, from: Vec3, dir: Vec3, mut new: impl FnMut(Fault)) {
        for w in self.watched.clone().iter() {
            // slabs of the part's box
            let (a, b) = ((w.low - from) / dir, (w.high - from) / dir);
            let (near, far) = (a.min(b).max_element(), a.max(b).min_element());
            let through = near <= far && far > 0.0 && near < 0.8;
            // iron stops it; a shaft or a gear shrugs it off
            if through && !matches!(w.fault, Fault::Engine | Fault::Gearbox | Fault::Driveshaft) && self.fail(w.fault, 0.9) {
                new(w.fault);
            }
        }
    }

    /// Does the engine turn?
    #[must_use]
    pub fn runs(&self) -> bool {
        use Fault as F;
        ![F::Engine, F::Seized, F::Battery, F::Pack, F::FlatBattery, F::OutOfFuel].iter().any(|f| self.has(*f))
    }

    /// What is left of its power, 0..1.
    #[must_use]
    pub fn power(&self) -> f32 {
        if !self.runs() {
            return 0.0;
        }
        let hot = if self.electric { 1.0 } else { (1.0 - (self.heat - 122.0) / 40.0).clamp(0.35, 1.0) };
        hot * (1.0 - 0.5 * self.wear) * if self.has(Fault::Intake) { 0.85 } else { 1.0 }
    }

    /// Does what the gearbox gives reach the wheels?
    #[must_use]
    pub fn drives(&self) -> bool {
        !self.has(Fault::Driveshaft)
    }

    /// What is left of the brakes: the pedal of a car without fluid still works one circuit.
    #[must_use]
    pub fn brakes(&self) -> f32 {
        0.3 + 0.7 * self.brake_fluid
    }

    /// White steam from the bay, 0..1.
    #[must_use]
    pub fn steam(&self) -> f32 {
        if self.electric || self.dry || self.water <= 0.05 {
            return 0.0;
        }
        let hot = ((self.heat - 60.0) / 40.0).clamp(0.0, 1.0);
        let left = (self.water / 3.0).min(1.0);
        left * (hot * (self.water_leak / 0.12).min(1.0)).max(((self.heat - BOILS + 4.0) / 6.0).clamp(0.0, 1.0))
    }

    /// One tick. New trouble goes to `new`; true when it catches fire.
    pub(super) fn step(&mut self, w: &Work, dt: f32, tick: u32, mut new: impl FnMut(Fault)) -> bool {
        if self.has(Fault::Brakes) {
            // it is the foot that pumps it out
            self.brake_fluid = (self.brake_fluid - (0.01 + 0.25 * w.pedal) * dt).max(0.0);
        }
        if self.electric {
            self.smoulders += if self.has(Fault::Pack) { dt } else { 0.0 };
            return self.smoulders > 25.0;
        }
        let runs = self.runs() && w.on;
        let kw = if runs { w.kw.max(0.0) } else { 0.0 };
        self.water = (self.water - self.water_leak * dt).max(0.0);
        self.oil = (self.oil - self.oil_leak * dt * if runs { 1.0 } else { 0.3 }).max(0.0);
        // a quarter of a kilogram for each kilowatt hour, and a litre an hour at idle
        let burnt = if runs { (kw * 0.33 + 1.0) / 3600.0 } else { 0.0 };
        self.fuel = (self.fuel - (self.fuel_leak + burnt) * dt).max(0.0);
        if self.fuel <= 0.0 && self.fail(Fault::OutOfFuel, 1.0) {
            new(Fault::OutOfFuel);
        }
        if self.has(Fault::Belt) && runs {
            self.charge -= dt / 600.0;
            if self.charge <= 0.0 && self.fail(Fault::FlatBattery, 1.0) {
                new(Fault::FlatBattery);
            }
        }

        // heat, in kW and kJ
        let into = if runs { 8.0 + 0.45 * kw } else { 0.0 };
        let holds = 60.0 + 4.2 * self.water;
        let wind = (w.speed / 22.0).min(1.0);
        let fan = if self.has(Fault::Fan) || !runs { 0.02 } else { 0.35 };
        let pump = if self.has(Fault::Belt) || !runs { 0.12 } else { 1.0 };
        let full = if self.dry { 1.0 } else { (self.water / (0.7 * WATER)).min(1.0) };
        let open = ((self.heat - 85.0) / 10.0).clamp(0.0, 1.0);
        let over = self.heat - w.air_c;
        let out = (0.55 * w.most_kw + 14.0) * over / 75.0 * wind.max(fan) * pump * full * open + 0.03 * over;
        self.heat += (into - out) / holds * dt;
        if !self.dry && self.heat > BOILS && self.water > 0.0 {
            // the rest of the heat goes into steam
            let steam = ((self.heat - BOILS) * holds / 2257.0).min(self.water);
            self.water -= steam * (2.0 * dt).min(1.0);
            self.heat -= steam * 2257.0 / holds * (2.0 * dt).min(1.0);
        }
        if self.heat > BOILS - 1.0 && self.fail(Fault::Overheating, 1.0) {
            new(Fault::Overheating);
        } else if self.heat < 100.0 {
            self.failed[Fault::Overheating as usize] = false;
        }

        // bearings: too hot, or dry
        if runs {
            let hot = ((self.heat - 135.0) / 25.0).clamp(0.0, 2.0) / 20.0;
            let starved = (1.0 - self.oil).clamp(0.0, 1.0) * (w.rpm / 6000.0).clamp(0.1, 1.2) / 25.0;
            self.wear = (self.wear + (hot + starved) * dt).min(1.0);
            if self.wear >= 1.0 && self.fail(Fault::Seized, 1.0) {
                new(Fault::Seized);
            }
        }

        // petrol needs a spark or something hot; oil only burns on a very hot engine
        let petrol = if self.fuel_leak > 0.0 && self.fuel > 0.0 { if w.sparks { 0.10 } else if runs { 0.012 } else { 0.002 } } else { 0.0 };
        let greasy = if self.oil_leak > 0.0 && self.heat > 130.0 { 0.03 } else { 0.0 };
        let chance = (petrol + greasy) * dt;
        chance > 0.0 && 0.5 + 0.5 * hash11(tick ^ 0x0F19_E11A) < chance
    }

    pub(super) fn numbers(&self) -> [f32; 7] {
        [self.water, self.oil, self.fuel, self.brake_fluid, self.charge, self.wear, self.heat]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bay() -> Bay {
        Bay {
            watched: Arc::new([]),
            electric: false,
            dry: false,
            failed: [false; ALL],
            water: WATER,
            oil: OIL,
            fuel: 30.0,
            water_leak: 0.0,
            oil_leak: 0.0,
            fuel_leak: 0.0,
            brake_fluid: 1.0,
            charge: 1.0,
            wear: 0.0,
            heat: 85.0,
            smoulders: 0.0,
        }
    }

    /// Cruising for so many seconds; when each thing went wrong.
    fn go(b: &mut Bay, kw: f32, speed: f32, secs: u32) -> Vec<(Fault, f32)> {
        let w = Work { kw, most_kw: 150.0, rpm: 2500.0, speed, air_c: 25.0, on: true, ..Work::default() };
        let mut seen = vec![];
        for k in 0..secs * 120 {
            b.step(&w, 1.0 / 120.0, k, |f| seen.push((f, k as f32 / 120.0)));
        }
        println!("{kw} kW at {speed} m/s: {seen:.0?}, {:.0} degrees, wear {:.2}", b.heat, b.wear);
        seen
    }

    #[test]
    fn a_sound_engine_stays_cool() {
        assert!(go(&mut bay(), 150.0, 45.0, 600).is_empty(), "flat out");
        assert!(go(&mut bay(), 0.0, 0.0, 1200).is_empty(), "in a jam");
        assert!(go(&mut bay(), 60.0, 14.0, 600).is_empty(), "uphill");
    }

    #[test]
    fn without_water_it_boils_and_then_seizes() {
        let mut b = bay();
        b.fail(Fault::Radiator, 1.5);
        let seen = go(&mut b, 25.0, 20.0, 900);
        let at = |f: Fault| seen.iter().find(|s| s.0 == f).unwrap_or_else(|| panic!("no {f:?}")).1;
        assert!((40.0..240.0).contains(&at(Fault::Overheating)));
        assert!(at(Fault::Seized) > at(Fault::Overheating) + 10.0 && b.power() == 0.0);
    }

    #[test]
    fn without_a_fan_it_only_boils_standing_still() {
        let mut b = bay();
        b.fail(Fault::Fan, 1.0);
        assert!(go(&mut b, 25.0, 25.0, 600).is_empty());
        assert_eq!(go(&mut b, 0.0, 0.0, 900).first().map(|s| s.0), Some(Fault::Overheating));
    }

    #[test]
    fn without_oil_it_seizes_without_a_belt_it_goes_flat() {
        let mut b = bay();
        b.fail(Fault::Oil, 1.5);
        let seen = go(&mut b, 25.0, 25.0, 400);
        assert_eq!(seen.first().map(|s| s.0), Some(Fault::Seized));
        assert!(seen[0].1 > 60.0, "it lasts a while: {seen:?}");
        let mut b = bay();
        b.fail(Fault::Belt, 1.0);
        assert!(go(&mut b, 0.0, 30.0, 700).iter().any(|s| s.0 == Fault::Overheating || s.0 == Fault::FlatBattery));
    }

    #[test]
    fn brakes_fade_as_they_are_used() {
        let mut b = bay();
        b.fail(Fault::Brakes, 1.0);
        let press = Work { pedal: 1.0, ..Work::default() };
        let start = b.brakes();
        (0..120 * 5).for_each(|k| drop(b.step(&press, 1.0 / 120.0, k, |_| ())));
        assert!(start == 1.0 && b.brakes() < 0.35);
    }

    #[test]
    fn leaking_petrol_burns_when_it_meets_sparks() {
        let lit = |sparks: bool| {
            let mut b = bay();
            b.fail(Fault::FuelTank, 1.2);
            let w = Work { sparks, ..Work::default() };
            (0..120 * 60).find(|k| b.step(&w, 1.0 / 120.0, *k, |_| ())).map(|k| k as f32 / 120.0)
        };
        println!("sparks {:?}, none {:?}", lit(true), lit(false));
        assert!(lit(true).is_some());
    }
}
