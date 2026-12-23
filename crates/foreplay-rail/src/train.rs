// SPDX-License-Identifier: MPL-2.0
//! The whole train on its line: where every vehicle stands, how its bogies turn, and the steam and
//! smoke it leaves behind.

use crate::alignment::Alignment;
use crate::engine::{self, EngineSpec};
use crate::model::{Model, chance, v};
use crate::ride::{Plan, Running};
use crate::{cab, carriage, rooms, tender};
use bevy_math::{Affine3A, Vec2, Vec3};

/// What a vehicle is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stock {
    Engine,
    Tender,
    /// Luggage van and the sleeping cars carry their number on the side.
    Van(&'static str),
    Sleeping(&'static str),
    Dining,
    Saloon,
}

/// Faces of the buffers beyond the beam or the body.
const TENDER_BUFFER: f32 = 0.591;
/// Half a carriage over its buffers.
const CAR_REACH: f32 = 10.296;
/// Engine and tender are close coupled by a bar.
const DRAWBAR: f32 = 0.12;

impl Stock {
    #[must_use]
    pub fn build(self) -> Model {
        match self {
            Self::Engine => EngineSpec::moire().build(),
            Self::Tender => tender::build("DAMASK"),
            Self::Van(n) => rooms::van(n),
            Self::Sleeping(n) => rooms::sleeping(n),
            Self::Dining => rooms::dining(),
            Self::Saloon => rooms::saloon(),
        }
    }

    /// The vehicle for people on foot, from its own `model`; nothing to walk on in the tender.
    #[must_use]
    pub fn plan(self, model: &Model) -> Option<Plan> {
        // cloth gives way
        let hard = |n: &str| !["curtain", "drape", "lace", "tassel", "pelmet", "towel"].iter().any(|k| n.contains(k));
        match self {
            Self::Tender => None,
            Self::Engine => {
                let mut p = Plan::of(model, Vec2::new(-1.44, -engine::LENGTH - 0.05), Vec2::new(1.44, -8.94), cab::FLOOR, hard);
                // the chain across the way up
                for x in [-1.40f32, 1.40] {
                    p.fill(Vec2::new(x - 0.04, -engine::LENGTH - 0.05), Vec2::new(x + 0.04, -8.94), true);
                }
                p.fill(Vec2::new(-1.44, -engine::LENGTH - 0.05), Vec2::new(1.44, -engine::LENGTH + 0.03), true);
                Some(p)
            }
            _ => {
                let mut p = Plan::of(model, Vec2::new(-carriage::OUT, -CAR_REACH - 0.03), Vec2::new(carriage::OUT, CAR_REACH + 0.03), carriage::FLOOR, hard);
                p.roof = Some([4.028, 0.95]);
                // beside the gangway there is only air
                for (z0, z1) in [(-CAR_REACH - 0.03, -carriage::HALF), (carriage::HALF, CAR_REACH + 0.03)] {
                    for s in [-1.0f32, 1.0] {
                        p.fill(Vec2::new((s * 0.45).min(s * 1.5), z0), Vec2::new((s * 0.45).max(s * 1.5), z1), true);
                    }
                }
                Some(p)
            }
        }
    }
}

/// Vehicles from the front.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Train {
    pub stock: Vec<Stock>,
}

/// A vehicle in its place, with the bones of its model.
#[derive(Clone, Debug)]
pub struct Standing {
    pub stock: Stock,
    pub at: Affine3A,
    pub pose: Vec<Affine3A>,
}

/// Turn of a bogie at `s` under a body standing at `body`.
fn swivel(line: &Alignment, body: &Affine3A, s: f32) -> f32 {
    let d = body.inverse().transform_vector3a(line.at(s).matrix3.z_axis);
    d.x.atan2(d.z)
}

impl Train {
    /// Engine, luggage, two sleeping cars, dining car, saloon, luggage.
    #[must_use]
    pub fn grand_express() -> Self {
        Self { stock: vec![Stock::Engine, Stock::Tender, Stock::Van("1"), Stock::Sleeping("2"), Stock::Dining, Stock::Sleeping("3"), Stock::Saloon, Stock::Van("6")] }
    }

    /// Distance of each vehicle's own origin behind the front beam.
    #[must_use]
    pub fn spacing(&self) -> Vec<f32> {
        let mut u = 0.0;
        self.stock.iter().map(|s| match s {
            Stock::Engine => { u += engine::LENGTH + DRAWBAR; u - engine::LENGTH - DRAWBAR }
            Stock::Tender => { u += tender::LENGTH + TENDER_BUFFER; u - tender::LENGTH - TENDER_BUFFER }
            _ => { u += 2.0 * CAR_REACH; u - CAR_REACH }
        }).collect()
    }

    /// From the front beam to the last buffers.
    #[must_use]
    pub fn len(&self) -> f32 {
        self.spacing().last().map_or(0.0, |u| u + CAR_REACH)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stock.is_empty()
    }

    /// Every vehicle, with the front beam `s` metres along the line.
    #[must_use]
    pub fn at(&self, line: &Alignment, s: f32) -> Vec<Standing> {
        self.stock.iter().zip(self.spacing()).map(|(&stock, u)| {
            // carried at `s - near` and `s - far`, its origin `s - u`
            let carried = |near: f32, far: f32| line.chord(s - u - (near + far) * 0.5, (far - near) * 0.5) * Affine3A::from_translation(v(0.0, 0.0, (near + far) * 0.5));
            let (at, pose) = match stock {
                Stock::Engine => {
                    let at = carried(engine::BOGIE, engine::TRAILER);
                    (at, EngineSpec::moire().pose(s, swivel(line, &at, s - u - engine::BOGIE)))
                }
                Stock::Tender => {
                    let at = carried(tender::BOGIES[0], tender::BOGIES[1]);
                    (at, tender::pose(s, tender::BOGIES.map(|b| swivel(line, &at, s - u - b))))
                }
                _ => {
                    let at = carried(-carriage::PIVOT, carriage::PIVOT);
                    (at, carriage::pose(s, [carriage::PIVOT, -carriage::PIVOT].map(|b| swivel(line, &at, s - u + b))))
                }
            };
            Standing { stock, at, pose }
        }).collect()
    }

    /// The same with the bodies rocking on their springs; the wheels stay on the rails.
    #[must_use]
    pub fn running(&self, line: &Alignment, r: &Running) -> Vec<Standing> {
        let mut out = self.at(line, r.s);
        for ((i, c), u) in out.iter_mut().enumerate().zip(self.spacing()) {
            // the engine's motion hangs in its frame: it stands stiff
            if c.stock == Stock::Engine {
                continue;
            }
            let lean = r.rock(i, u);
            let back = lean.inverse();
            c.at *= lean;
            for b in &mut c.pose[1..] {
                *b = back * *b;
            }
        }
        out
    }
}

/// How the engine is worked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Working {
    /// Metres per second.
    pub speed: f32,
    /// 0 coasting, 1 pulling with all it has.
    pub effort: f32,
    /// 0 clean exhaust steam, 1 a fresh fire and black smoke.
    pub coal: f32,
    /// Cylinder cocks open, as when starting.
    pub cocks: bool,
    pub wind: Vec3,
}

/// A ball of smoke or steam.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Puff {
    pub at: Vec3,
    pub radius: f32,
    /// Share of light stopped per metre in its middle.
    pub thick: f32,
    /// 0 coal smoke, 1 steam.
    pub white: f32,
    pub seed: u32,
}

/// Seconds after which a puff has gone.
const LIFE: f32 = 16.0;

/// Smoke and steam in the air with the front beam at `s`. The same place always gives the same
/// cloud, so a film can be drawn frame by frame in any order.
#[must_use]
pub fn puffs(line: &Alignment, s: f32, w: &Working) -> Vec<Puff> {
    let mut out = vec![];
    let speed = w.speed.max(0.3);
    let gear = EngineSpec::moire().gear;
    // the chimney gives a beat for every quarter turn of the drivers, split so none looks round
    let beat = gear.driver_radius * std::f32::consts::FRAC_PI_2;
    let last = (s / beat).floor() as i64;
    let first = ((s - speed * LIFE) / beat).ceil() as i64;
    let mut give = |born: f32, from: Vec3, jet: Vec3, size: f32, thick: f32, white: f32, warm: f32, life: f32, seed: u32| {
        let t = (s - born) / speed;
        if !(0.0..life).contains(&t) {
            return;
        }
        let r = |k| chance(seed, k) - 0.5;
        let frame = line.at(born);
        let rolling = Vec3::from(frame.matrix3.z_axis) * speed;
        // air stops the jet within a second; what it carried along slows down with it
        let coast = 1.0 - (-t / 0.45).exp();
        let radius = size * (0.75 + 0.6 * chance(seed, 12)) * (1.0 + 3.0 * t.powf(0.72) + 0.25 * t);
        let sway = v(r(1), r(2) * 0.8, r(3)) * (0.35 + radius * 1.15) * coast;
        let fade = (1.0 - t / life).powf(1.4);
        out.push(Puff {
            at: frame.transform_point3(from) + (Vec3::from(frame.matrix3 * bevy_math::Vec3A::from(jet)) + rolling * 0.8) * (0.45 * coast) + Vec3::Y * (warm * t.powf(0.8)) + w.wind * (t * (0.4 + 0.6 * coast)) + sway,
            radius,
            thick: thick * (size / radius).powf(1.55) * fade,
            white,
            seed,
        });
    };
    let chimney = v(0.0, 4.26, -engine::CHIMNEY);
    for n in first..=last {
        for k in 0..3u32 {
            let seed = (n as u32).wrapping_mul(3).wrapping_add(k);
            let born = (n as f32 + 0.16 * k as f32) * beat;
            let hard = w.effort * [1.0, 0.75, 0.45][k as usize];
            give(born, chimney, v(0.0, 3.0 + 10.0 * hard, 0.0), 0.33, 5.0 + 17.0 * hard, (1.0 - w.coal * (0.55 + 0.45 * chance(seed, 9))).clamp(0.0, 1.0), 1.5, LIFE, seed);
        }
    }
    // a feather at the safety valves, whisps at the cylinder glands
    let small = 0.35;
    let from = ((s - speed * 2.5) / small).ceil() as i64;
    for n in from..=(s / small).floor() as i64 {
        let seed = (n as u32) ^ 0x5a5a_0000;
        let born = n as f32 * small;
        give(born, v(0.0, 3.62, -engine::VALVES), v(0.0, 7.0, 0.0), 0.07, 2.4, 1.0, 0.7, 2.2, seed);
        for side in [-1.0f32, 1.0] {
            give(born, v(side * engine::CYL_X, 0.86, -engine::CYLINDER + 0.45), v(side * 1.0, 0.4, 0.0), 0.06, 1.0, 1.0, 0.4, 1.4, seed ^ 0x77 ^ side.to_bits());
            if w.cocks {
                give(born, v(side * 1.25, 0.42, -engine::CYLINDER + 0.40), v(side * 7.0, -0.5, 1.5), 0.16, 5.0, 1.0, 0.5, 2.5, seed ^ 0x99 ^ side.to_bits());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffers_meet_and_nothing_overlaps() {
        let (_, hi) = tender::build("A").bounds("buffer head");
        let (lo, _) = tender::build("A").bounds("buffer head");
        assert!(hi.z <= 0.0 && (-lo.z - tender::LENGTH - TENDER_BUFFER).abs() < 0.02, "tender buffers reach {}", -lo.z - tender::LENGTH);
        let w = vec![];
        let car = carriage::Shell { left: w.clone(), right: w, board: "A", title: "B", number: "1" }.build();
        let (lo, hi) = car.bounds("buffer head");
        assert!((hi.z - CAR_REACH).abs() < 0.02 && (lo.z + CAR_REACH).abs() < 0.02, "car buffers reach {lo} {hi}");
    }

    #[test]
    fn every_bogie_stays_on_the_rails_in_a_curve() {
        let r = 300.0f32;
        let keys: Vec<Vec3> = (0..24).map(|i| { let a = i as f32 * 0.05; v(r * (1.0 - a.cos()), 0.0, r * a.sin()) }).collect();
        let line = Alignment::through(&keys, 20.0);
        let t = Train::grand_express();
        for c in t.at(&line, 250.0) {
            let bogies: Vec<Affine3A> = match c.stock {
                Stock::Engine => vec![c.pose[1]],
                Stock::Tender => vec![c.pose[1], c.pose[4]],
                _ => vec![c.pose[1], c.pose[4]],
            };
            for b in bogies {
                let b = c.at * b;
                let p = Vec3::from(b.translation);
                let off = (p - v(r, p.y, 0.0)).length() - r;
                assert!(off.abs() < 0.05, "{:?} is {off} off the line", c.stock);
                let ahead = Vec3::from(b.matrix3.z_axis);
                assert!(ahead.dot((p - v(r, p.y, 0.0)).normalize()).abs() < 0.004, "{:?} bogie is askew", c.stock);
            }
        }
    }

    #[test]
    fn smoke_rises_spreads_and_thins() {
        let line = Alignment::straight(500.0, 500.0);
        let w = Working { speed: 18.0, effort: 0.7, coal: 0.3, cocks: false, wind: v(1.0, 0.0, 0.0) };
        let p = puffs(&line, 500.0, &w);
        assert!(p.len() > 200 && p.len() < 4000, "{}", p.len());
        let mean = |f: &dyn Fn(&Puff) -> bool, g: &dyn Fn(&Puff) -> f32| { let q: Vec<f32> = p.iter().filter(|q| f(q)).map(g).collect(); q.iter().sum::<f32>() / q.len() as f32 };
        let (old, new) = (|q: &Puff| q.at.z < -150.0, |q: &Puff| q.at.z > -20.0 && q.radius > 0.2 && q.at.y > 4.0);
        assert!(mean(&old, &|q| q.at.y) > mean(&new, &|q| q.at.y) + 3.0);
        assert!(mean(&old, &|q| q.thick) < 0.3 * mean(&new, &|q| q.thick));
    }
}
