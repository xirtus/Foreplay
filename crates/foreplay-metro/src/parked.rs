// SPDX-License-Identifier: MPL-2.0
//! Cars along the kerb, from the garage in `foreplay-crumple`.

use crate::rails::mesh_of;
use crate::works::{Coat, Finish as F, Works};
use bevy_math::{DMat3, DVec3, Vec3};
use foreplay_crumple::CARS;
use foreplay_crumple::kit::{Car, Finish as K};

/// One of the garage's cars standing on y = 0, its nose along +X, its middle at the origin.
#[must_use]
pub fn car_at_kerb(number: usize, paint: Option<Vec3>) -> Works {
    stood(&CARS[number % CARS.len()], paint)
}

/// One of the garage's bicycles, standing the same way.
#[must_use]
pub fn bicycle(number: u32) -> Works {
    // the ones that are pedalled
    let all: Vec<_> = foreplay_crumple::cycles::CYCLES.iter().filter(|c| c.car.weighs < 40.0).collect();
    stood(&all[number as usize % all.len()].car, None)
}

fn stood(car: &Car, paint: Option<Vec3>) -> Works {
    let (parts, _) = (car.make)();
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for q in parts.iter().flat_map(|p| &p.mesh.points) {
        (lo, hi) = (lo.min(*q), hi.max(*q));
    }
    let turn = DMat3::from_rotation_y(std::f64::consts::FRAC_PI_2);
    let mid = -(turn * DVec3::new(0.0, 0.0, f64::from(lo.z + hi.z) * 0.5));
    let mut w = Works::default();
    for p in &parts {
        let c = coat(p.finish, car, paint);
        let shape = w.shape(mesh_of(&p.mesh, 42.0), c.finish);
        w.put(shape, c, mid, turn);
    }
    w
}

fn coat(f: K, car: &Car, paint: Option<Vec3>) -> Coat {
    let c = |finish, r: f32, g: f32, b: f32| Coat { finish, color: Vec3::new(r, g, b) };
    match f {
        K::Paint => Coat { finish: F::Lacquer, color: paint.unwrap_or(Vec3::from(car.trim.paint)) },
        K::Second => Coat { finish: F::Lacquer, color: Vec3::from(car.trim.second) * 0.8 },
        K::Chrome | K::Mirror => c(F::Polished, 0.80, 0.80, 0.79),
        K::Alloy | K::Silver | K::Tube => c(F::Stainless, 0.55, 0.55, 0.56),
        K::Steel | K::Iron => c(F::CastIron, 0.14, 0.135, 0.13),
        K::Under => c(F::Grimy, 0.03, 0.03, 0.03),
        K::Glass | K::Pane | K::LampGlass => c(F::Glass, 0.86, 0.91, 0.89),
        K::Red | K::RedLens | K::Tape => c(F::Enamel, 0.36, 0.012, 0.010),
        K::Amber | K::AmberLens => c(F::Enamel, 0.62, 0.20, 0.015),
        K::White | K::Dial => c(F::Moulded, 0.72, 0.71, 0.68),
        K::Tyre => c(F::Rubber, 0.022, 0.022, 0.023),
        K::Rubber | K::Black => c(F::Rubber, 0.018, 0.018, 0.018),
        K::Leather => Coat { finish: F::Moulded, color: Vec3::from(car.trim.seats) },
        K::Carpet => Coat { finish: F::Cloth, color: Vec3::from(car.trim.carpet) },
        K::Wood => c(F::Wood, 0.30, 0.16, 0.07),
        K::Cloth | K::Lining => c(F::Cloth, 0.42, 0.40, 0.36),
    }
}
