// SPDX-License-Identifier: MPL-2.0
//! Our everyday cars in the island's picture, with every part that one can see: lacquer, chrome,
//! lamps, seats behind real panes, somebody at the wheel, and wheels that roll.

use bevy_math::Vec3;
use foreplay_crumple::kit::{Finish, Piece, Trim};
use foreplay_motion::riding::Perch;
use foreplay_tessera_scatter::{SEE_THROUGH, ScatterPrototype};

use crate::fine::{FINISHED, Fine, Of, PANE, Pane, lacquer, pane, part};
use crate::folk::Folk;
use crate::render::Res;
use crate::house::Scene;

pub struct CarShape {
    pub hull: u32,
    pub panes: u32,
    pub driver: u32,
    pub wheels: [(u32, Vec3); 4],
    pub radius: f32,
}

/// How a finish looks.
pub enum Look {
    Lacquer,
    Part([f32; 3], Of),
    Pane([f32; 3], Pane),
}

/// As the game's own cars are painted (`foreplay-showcase`, `play/drive/parts.rs`).
pub fn look(f: Finish, t: &Trim) -> Look {
    use Of::{Dull, Gloss, Metal};
    // in the car it is darker than out in the street
    let inside = |c: [f32; 3], open: f32| Look::Part(c.map(|x| x * open), Dull);
    match f {
        Finish::Paint => Look::Lacquer,
        Finish::Second => Look::Part(t.second, Gloss),
        Finish::Third => Look::Part(t.carpet, Gloss),
        Finish::Moulded => Look::Part(t.second, Dull),
        Finish::Cladding => Look::Part([0.072, 0.071, 0.075], Dull),
        Finish::Under => Look::Part([0.012; 3], Dull),
        Finish::Chrome | Finish::Mirror => Look::Part([0.80, 0.81, 0.83], Metal),
        Finish::Steel | Finish::Tube => Look::Part([0.24; 3], Metal),
        Finish::Iron => Look::Part([0.05; 3], Dull),
        Finish::Silver => Look::Part([0.46, 0.46, 0.47], Metal),
        Finish::Brushed => Look::Part([0.50, 0.495, 0.48], Metal),
        Finish::Copper => Look::Part([0.72, 0.38, 0.23], Metal),
        Finish::Alloy => Look::Part([0.60, 0.60, 0.61], Metal),
        Finish::Gold => Look::Part([0.80, 0.52, 0.17], Metal),
        Finish::Titanium => Look::Part([0.46, 0.40, 0.34], Metal),
        Finish::Glass | Finish::Pane => Look::Pane([0.02, 0.03, 0.028], Pane::Clear),
        Finish::Smoked => Look::Pane([0.012, 0.014, 0.014], Pane::Smoked),
        Finish::LampGlass | Finish::Fluted => Look::Pane([0.5, 0.52, 0.53], Pane::Clear),
        Finish::RedLens => Look::Pane([0.42, 0.008, 0.006], Pane::Lens),
        Finish::AmberLens => Look::Pane([0.60, 0.17, 0.01], Pane::Lens),
        Finish::BlueLens => Look::Pane([0.03, 0.10, 0.62], Pane::Lens),
        Finish::Tape => Look::Part([0.23, 0.008, 0.015], Gloss),
        Finish::Red | Finish::GlowRed => Look::Part([0.42, 0.01, 0.01], Gloss),
        Finish::Amber | Finish::GlowAmber => Look::Part([0.60, 0.17, 0.01], Gloss),
        Finish::GlowBlue => Look::Part([0.10, 0.30, 0.80], Gloss),
        Finish::GlowGreen => Look::Part([0.05, 0.60, 0.15], Gloss),
        Finish::Tyre => Look::Part([0.026, 0.025, 0.024], Dull),
        Finish::White => Look::Part([0.58, 0.57, 0.54], Dull),
        Finish::Rubber | Finish::Black => Look::Part([0.016; 3], Dull),
        Finish::Carbon => Look::Part([0.022, 0.022, 0.024], Gloss),
        Finish::Leather | Finish::Weave | Finish::Fascia => inside(t.seats, 0.5),
        Finish::Carpet => inside(t.carpet, 0.4),
        Finish::FasciaDark => inside(t.carpet, 0.35),
        Finish::Walnut => inside([0.085, 0.038, 0.017], 0.6),
        Finish::Wood => Look::Part([0.24, 0.10, 0.03], Gloss),
        Finish::Cloth => inside([0.03, 0.03, 0.032], 0.7),
        Finish::Lining => inside([0.40, 0.38, 0.34], 0.4),
        Finish::Dial => inside([0.02; 3], 0.8),
    }
}

fn bounds(p: &Piece) -> (Vec3, Vec3) {
    p.mesh.points.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), q| (a.min(*q), b.max(*q)))
}

/// Where this car holds its driver: on the left seat, hands on the wheel, a foot on the pedals.
fn seat(pieces: &[Piece]) -> Option<Perch> {
    let find = |names: &[&str]| names.iter().find_map(|n| pieces.iter().find(|p| p.name == *n)).map(bounds);
    let (lo, hi) = find(&["front seat cushion left", "seat left"])?;
    let (wheel_lo, wheel_hi) = find(&["steering wheel"])?;
    let (pedal_lo, pedal_hi) = find(&["pedals"])?;
    // a seat in one piece with its back leans further than a cushion
    let whole = hi.y - lo.y > 0.5;
    let sit = Vec3::new((lo.x + hi.x) * 0.5, if whole { lo.y + 0.17 } else { hi.y - 0.07 }, lo.z + if whole { 0.40 } else { 0.21 });
    let middle = (wheel_lo + wheel_hi) * 0.5;
    let size = (wheel_hi - wheel_lo) * 0.5;
    // the top of the wheel is further from the driver than its foot
    let up = Vec3::new(0.0, size.y, size.z).normalize_or(Vec3::Y);
    let (sin, cos) = 20f32.to_radians().sin_cos();
    let hold = |side: f32| middle + (Vec3::X * side * cos + up * sin) * size.x * 0.95;
    let rim = |side: f32| Vec3::X * side * sin - up * cos;
    let foot = |x: f32, z: f32| Vec3::new(x, (pedal_lo.y + pedal_hi.y) * 0.5 - 0.02, z);
    Some(Perch {
        seat: sit,
        grips: [hold(1.0), hold(-1.0)],
        outward: [rim(1.0), rim(-1.0)],
        feet: [foot(pedal_hi.x, pedal_lo.z - 0.05), foot(pedal_lo.x + 0.03, pedal_lo.z - 0.02)],
        toes_down: [-0.65; 2],
        ..Perch::default()
    })
}

/// The car called `name`, with `driver` in it.
pub fn car(s: &mut Scene, name: &str, driver: &str, index: usize) -> Res<CarShape> {
    let c = foreplay_crumple::CARS.iter().find(|c| c.name == name).ok_or_else(|| format!("no car is called {name}"))?;
    let (pieces, _) = (c.make)();
    // hull first, then front left, front right, rear left, rear right
    let mut parts: [Fine; 5] = Default::default();
    let mut panes = Fine::default();
    let mut hubs = [Vec3::ZERO; 4];
    for p in &pieces {
        let (lo, hi) = bounds(p);
        let axle = ["front ", "rear "].iter().position(|a| p.name.starts_with(a));
        let turns = [" tyre ", " wheel ", " brake disc "].iter().any(|w| p.name.contains(w));
        let slot = match axle {
            Some(rear) if turns => 1 + 2 * rear + usize::from(lo.x + hi.x < 0.0),
            _ => 0,
        };
        if slot > 0 && p.finish == Finish::Tyre {
            hubs[slot - 1] = (lo + hi) * 0.5;
        }
        let normals = p.mesh.normals();
        let points = p.mesh.points.iter().copied().zip(normals);
        let tris = p.mesh.tris.iter().flatten().copied();
        match look(p.finish, &c.trim) {
            Look::Lacquer => parts[slot].join(points.map(|(q, n)| lacquer(q, n)), tris),
            Look::Part(colour, of) => parts[slot].join(points.map(|(q, n)| part(q, n, colour, of)), tris),
            Look::Pane(colour, of) => panes.join(points.map(|(q, n)| pane(q, n, colour, of)), tris),
        }
    }
    if hubs.contains(&Vec3::ZERO) {
        return Err(format!("{name} lacks a wheel").into());
    }
    let middle = (hubs.iter().sum::<Vec3>() * 0.25).with_y(0.0);
    let mut put = |f: &Fine, from: Vec3, near: f32, sizes: [f32; 3], material: u32| {
        let f = f.clone().change(|v| v.pos = (Vec3::from(v.pos) - from).to_array());
        let lods = [(near, sizes[0]), (0.018, sizes[1]), (0.05, sizes[2]), (0.16, 0.0)];
        let lods = lods.into_iter().enumerate().map(|(k, (cell, min_px))| {
            let shut = |v: &mut foreplay_tessera_scatter::ScatterVertex| {
                // behind the panes of the far shapes there is nothing much to see
                if material != FINISHED && k > 0 && v.aux < 2.0 {
                    v.aux = Pane::Shut as u8 as f32 + v.aux.fract();
                }
            };
            f.thinned(cell).change(shut).lod(min_px)
        });
        s.protos.push(ScatterPrototype { lods: lods.collect(), material, two_sided: true });
        s.protos.len() as u32 - 1
    };
    let hull = put(&parts[0], middle, 0.004, [320.0, 90.0, 24.0], FINISHED);
    let glass = put(&panes, middle, 0.006, [150.0, 60.0, 24.0], PANE | SEE_THROUGH);
    let wheels = [0, 1, 2, 3].map(|k| (put(&parts[k + 1], hubs[k], 0.004, [48.0, 14.0, 4.0], FINISHED), hubs[k] - middle));
    let perch = seat(&pieces).ok_or_else(|| format!("{name} has no seat for a driver"))?;
    let roof = |p: Vec3| {
        let above = |q: &&Vec3| (q.x - p.x).abs() < 0.10 && (q.z - p.z).abs() < 0.10 && q.y > perch.seat.y + 0.62;
        pieces.iter().filter(|p| !p.name.contains("head rest")).flat_map(|p| &p.mesh.points).filter(above).map(|q| q.y).fold(f32::MAX, f32::min)
    };
    let sits = Folk::new(driver, index)?.at_the_wheel(perch, roof, -middle)?;
    // gone where the panes shut
    let lods = vec![sits.clone().lod(100.0), sits.thinned(0.03).lod(0.0)];
    s.protos.push(ScatterPrototype { lods, material: FINISHED, two_sided: true });
    Ok(CarShape { hull, panes: glass, driver: s.protos.len() as u32 - 1, wheels, radius: hubs[0].y })
}
