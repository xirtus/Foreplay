// SPDX-License-Identifier: MPL-2.0
//! What the car's finishes look like, and how a posed car becomes a scene.

use bevy_math::Vec3;
use foreplay_crumple::kit::{Finish as F, Trim};
use foreplay_crumple::shape::Mesh;
use foreplay_crumple::trace::{Cover, Look, Scene, smooth};

pub fn look(f: F, trim: &Trim) -> Look {
    let m = |b: [f32; 3], metal: f32, rough: f32| Look { base: Vec3::from(b), metal, rough, ..Look::default() };
    match f {
        F::Paint => Look { base: Vec3::from(trim.paint), metal: trim.metal, rough: 0.38, coat: 1.0, coat_rough: 0.02, flake: 0.12 * trim.metal, ..Look::default() },
        F::Second => Look { base: Vec3::from(trim.second), rough: 0.38, coat: 1.0, coat_rough: 0.02, ..Look::default() },
        F::Third => Look { base: Vec3::from(trim.carpet), rough: 0.38, coat: 1.0, coat_rough: 0.02, ..Look::default() },
        F::Moulded => Look { bump: 0.05, bump_size: 0.0012, ..m(trim.second, 0.0, 0.62) },
        F::Cladding => Look { bump: 0.05, bump_size: 0.0012, ..m([0.072, 0.071, 0.075], 0.0, 0.62) },
        F::Under => m([0.03; 3], 0.0, 0.6),
        F::Chrome | F::Mirror => m([0.86, 0.87, 0.89], 1.0, 0.05),
        F::Steel | F::Tube => m([0.45, 0.45, 0.46], 1.0, 0.35),
        F::Iron => m([0.12; 3], 0.6, 0.6),
        F::Silver => m([0.46, 0.46, 0.47], 0.55, 0.42),
        F::Brushed => Look { brush: 0.11, ..m([0.56, 0.555, 0.54], 1.0, 0.30) },
        F::Copper => m([0.80, 0.42, 0.26], 1.0, 0.16),
        F::Alloy => m([0.75, 0.75, 0.76], 1.0, 0.25),
        F::Glass | F::Pane | F::LampGlass => Look { base: Vec3::new(0.93, 0.97, 0.95), rough: 0.02, clear: 1.0, ..Look::default() },
        F::Fluted => Look { base: Vec3::new(0.93, 0.97, 0.95), rough: 0.02, clear: 1.0, cover: Cover::Flutes, ..Look::default() },
        F::Smoked => Look { base: Vec3::new(0.16, 0.17, 0.17), rough: 0.02, clear: 1.0, ..Look::default() },
        F::RedLens => Look { base: Vec3::new(0.80, 0.035, 0.03), rough: 0.02, clear: 1.0, cover: Cover::Pillows, ..Look::default() },
        F::AmberLens => Look { base: Vec3::new(0.92, 0.42, 0.05), rough: 0.02, clear: 1.0, cover: Cover::Pillows, ..Look::default() },
        F::BlueLens => Look { base: Vec3::new(0.04, 0.14, 0.90), rough: 0.02, clear: 1.0, ..Look::default() },
        F::Tape => m([0.27, 0.010, 0.018], 0.0, 0.22),
        F::Red => m([0.5, 0.01, 0.01], 0.0, 0.05),
        F::Amber => m([0.7, 0.2, 0.01], 0.0, 0.05),
        F::Tyre => Look { dust: 0.35, ..m([0.030, 0.029, 0.028], 0.0, 0.9) },
        F::White => Look { dust: 0.15, ..m([0.62, 0.61, 0.58], 0.0, 0.7) },
        F::Rubber | F::Black => m([0.015; 3], 0.0, 0.6),
        F::Leather => Look { cover: Cover::Leather, ..m(trim.seats, 0.0, 0.45) },
        F::Weave => Look { cover: Cover::Hopsack, ..m(trim.seats, 0.0, 0.95) },
        F::Carpet => Look { cover: Cover::Carpet, ..m(trim.carpet.map(|c| (c * 1.6).min(0.9)), 0.0, 1.0) },
        F::Walnut => Look { coat: 0.6, coat_rough: 0.16, ..m([0.085, 0.038, 0.017], 0.0, 0.45) },
        F::Wood => Look { coat: 1.0, coat_rough: 0.05, ..m([0.28, 0.11, 0.03], 0.0, 0.4) },
        F::Cloth => Look { cover: Cover::Canvas, ..m([0.03, 0.03, 0.032], 0.0, 0.95) },
        F::Lining => m([0.42, 0.40, 0.36], 0.0, 0.95),
        F::Dial => m([0.02; 3], 0.0, 0.3),
        F::Carbon => Look { coat: 1.0, coat_rough: 0.04, weave: 0.0022, ..m([0.020, 0.0205, 0.022], 0.25, 0.36) },
        F::Gold => m([0.80, 0.52, 0.17], 1.0, 0.20),
        F::Fascia => Look { bump: 0.05, bump_size: 0.0007, ..m(trim.seats, 0.0, 0.52) },
        F::FasciaDark => Look { bump: 0.05, bump_size: 0.0007, ..m(trim.carpet.map(|c| c * 0.55), 0.0, 0.50) },
        F::Titanium => m([0.46, 0.40, 0.34], 1.0, 0.28),
        F::GlowBlue => Look { glow: Vec3::new(0.45, 1.6, 4.2), ..m([0.10, 0.20, 0.30], 0.0, 0.3) },
        F::GlowAmber => Look { glow: Vec3::new(3.4, 1.15, 0.10), ..m([0.30, 0.12, 0.02], 0.0, 0.3) },
        F::GlowRed => Look { glow: Vec3::new(3.2, 0.10, 0.06), ..m([0.30, 0.02, 0.02], 0.0, 0.3) },
        F::GlowGreen => Look { glow: Vec3::new(0.25, 2.6, 0.55), ..m([0.03, 0.25, 0.06], 0.0, 0.3) },
    }
}

pub fn concrete() -> Look {
    Look { base: Vec3::splat(0.42), rough: 0.9, bump: 0.12, bump_size: 0.012, ..Look::default() }
}

pub fn asphalt() -> Look {
    Look { base: Vec3::splat(0.11), rough: 0.85, bump: 0.5, bump_size: 0.006, ..Look::default() }
}

/// The cloth of a part goes by what the part is: seats are woven coarse, floors have a pile.
fn covering(name: &str, finish: F, k: Look) -> Look {
    if name.contains("stitches") {
        return Look { base: Vec3::new(0.62, 0.54, 0.42), rough: 0.7, ..k };
    }
    // the car's own colours in cloth, and the coloured vinyl of dashes and door casings
    if finish == F::Leather && name.contains("woven") {
        return Look { cover: Cover::Hopsack, rough: 0.95, ..k };
    }
    if finish == F::Leather && name.contains("velour") {
        return Look { cover: Cover::Carpet, rough: 1.0, ..k };
    }
    if finish == F::Carpet && ["dash", "door casing", "steering", "horn", "handle", "vinyl"].iter().any(|w| name.contains(w)) {
        return Look { cover: Cover::Leather, rough: 0.55, ..k };
    }
    // solid coloured lamps are clear plastic over moulded prisms
    if matches!(finish, F::Red | F::Amber) && ["lamp", "marker", "reflector", "signal", "lens", "light"].iter().any(|w| name.contains(w)) {
        let base = if finish == F::Red { Vec3::new(0.62, 0.018, 0.012) } else { Vec3::new(0.90, 0.33, 0.02) };
        return Look { cover: Cover::Prisms, base, metal: 1.0, rough: 0.24, ..k };
    }
    if finish == F::White && ["reversing lamp", "turn lamp", "turn signal"].iter().any(|w| name.contains(w)) {
        return Look { cover: Cover::Prisms, base: Vec3::splat(0.86), metal: 1.0, rough: 0.24, dust: 0.0, ..k };
    }
    // dials are lit from behind
    if name.starts_with("dial ") && matches!(finish, F::White | F::Red | F::Amber) {
        return Look { glow: k.base * 0.9, ..k };
    }
    if finish != F::Cloth {
        return k;
    }
    let is = |w: &[&str]| w.iter().any(|w| name.contains(w));
    if is(&["seat", "chair", "bench", "rest"]) && !is(&["wall", "runner"]) {
        Look { cover: Cover::Hopsack, base: Vec3::new(0.052, 0.054, 0.060), ..k }
    } else if is(&["mat", "carpet", "floor", "wheelhouse", "boot"]) {
        Look { cover: Cover::Carpet, base: k.base * 1.6, ..k }
    } else {
        k
    }
}

/// Shading normals of a mesh, worked out where the part is flat on the bench.
pub fn put(scene: &mut Scene, points: &[Vec3], made: &[Vec3], tris: &[[u32; 3]], k: Look) -> u16 {
    scene.looks.push(k);
    let l = scene.looks.len() as u16 - 1;
    scene.normals.extend(smooth(points, tris, &vec![0; tris.len()], 32.0));
    scene.tris.extend(tris.iter().map(|t| t.map(|i| points[i as usize])));
    scene.look.extend(std::iter::repeat_n(l, tris.len()));
    // parts torn into new points have no old place for them
    let made = if made.len() == points.len() { made } else { points };
    scene.rest.extend(tris.iter().map(|t| t.map(|i| made[i as usize])));
    l
}

/// Add one part. `points` is where it is, `made` its points as it was made (the same when it has not
/// moved); `worn` says how far each triangle has been strained.
#[allow(clippy::too_many_arguments)]
pub fn part(scene: &mut Scene, name: &str, points: &[Vec3], made: &[Vec3], tris: &[[u32; 3]], worn: &[f32], finish: F, trim: &Trim) {
    let from = scene.look.len();
    let l = put(scene, points, made, tris, covering(name, finish, look(finish, trim)));
    // laminated glass that has cracked; paint that has flaked off the hardest folds
    let hurt = match finish {
        F::Glass => Some((2e-3, Look { craze: 0.013, ..look(finish, trim) })),
        F::Paint => Some((0.42, look(F::Steel, trim))),
        _ => None,
    };
    if let Some((at, k)) = hurt
        && worn.iter().any(|w| *w > at) {
            scene.looks.push(k);
            for (s, w) in scene.look[from..].iter_mut().zip(worn) {
                if *w > at {
                    *s = l + 1;
                }
            }
        }
}

pub fn solid(scene: &mut Scene, m: &Mesh, k: Look) {
    put(scene, &m.points, &m.points, &m.tris, k);
}
