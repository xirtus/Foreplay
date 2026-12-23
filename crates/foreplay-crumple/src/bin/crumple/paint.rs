// SPDX-License-Identifier: MPL-2.0
//! What the car's finishes look like, and how a posed car becomes a scene.

use bevy_math::Vec3;
use foreplay_crumple::kit::{Finish as F, Trim};
use foreplay_crumple::shape::Mesh;
use foreplay_crumple::trace::{Look, Scene, smooth};

pub fn look(f: F, trim: &Trim) -> Look {
    let m = |b: [f32; 3], metal: f32, rough: f32| Look { base: Vec3::from(b), metal, rough, ..Look::default() };
    match f {
        F::Paint => Look { base: Vec3::from(trim.paint), metal: trim.metal, rough: 0.38, coat: 1.0, coat_rough: 0.02, flake: 0.12 * trim.metal, ..Look::default() },
        F::Second => Look { base: Vec3::from(trim.second), rough: 0.38, coat: 1.0, coat_rough: 0.02, ..Look::default() },
        F::Under => m([0.03; 3], 0.0, 0.6),
        F::Chrome | F::Mirror => m([0.86, 0.87, 0.89], 1.0, 0.05),
        F::Steel | F::Tube => m([0.45, 0.45, 0.46], 1.0, 0.35),
        F::Iron => m([0.12; 3], 0.6, 0.6),
        F::Silver => m([0.46, 0.46, 0.47], 0.55, 0.42),
        F::Brushed => Look { brush: 0.11, ..m([0.56, 0.555, 0.54], 1.0, 0.30) },
        F::Copper => m([0.80, 0.42, 0.26], 1.0, 0.16),
        F::Alloy => m([0.75, 0.75, 0.76], 1.0, 0.25),
        F::Glass | F::Pane | F::LampGlass => Look { base: Vec3::new(0.93, 0.97, 0.95), rough: 0.02, clear: 1.0, ..Look::default() },
        F::RedLens => Look { base: Vec3::new(0.80, 0.035, 0.03), rough: 0.02, clear: 1.0, ..Look::default() },
        F::AmberLens => Look { base: Vec3::new(0.92, 0.42, 0.05), rough: 0.02, clear: 1.0, ..Look::default() },
        F::BlueLens => Look { base: Vec3::new(0.04, 0.14, 0.90), rough: 0.02, clear: 1.0, ..Look::default() },
        F::Tape => m([0.27, 0.010, 0.018], 0.0, 0.22),
        F::Red => m([0.5, 0.01, 0.01], 0.0, 0.05),
        F::Amber => m([0.7, 0.2, 0.01], 0.0, 0.05),
        F::Tyre => Look { dust: 0.35, ..m([0.030, 0.029, 0.028], 0.0, 0.9) },
        F::White => Look { dust: 0.15, ..m([0.62, 0.61, 0.58], 0.0, 0.7) },
        F::Rubber | F::Black => m([0.015; 3], 0.0, 0.6),
        F::Leather => m(trim.seats, 0.0, 0.45),
        F::Carpet => m(trim.carpet, 0.0, 1.0),
        F::Wood => Look { coat: 1.0, coat_rough: 0.05, ..m([0.28, 0.11, 0.03], 0.0, 0.4) },
        F::Cloth => m([0.03, 0.03, 0.032], 0.0, 0.95),
        F::Lining => m([0.42, 0.40, 0.36], 0.0, 0.95),
        F::Dial => m([0.02; 3], 0.0, 0.3),
        F::Enamel => m([0.80, 0.80, 0.78], 0.0, 0.34),
        F::Yellow => m([0.72, 0.42, 0.010], 0.0, 0.32),
        F::Linen => m([0.70, 0.70, 0.69], 0.0, 0.95),
        F::Lit => Look { glow: Vec3::new(1.0, 0.95, 0.86) * 17.0, ..m([0.8; 3], 0.0, 0.5) },
        F::Screen => Look { glow: Vec3::new(0.10, 0.62, 0.34), ..m([0.02; 3], 0.0, 0.1) },
    }
}

pub fn concrete() -> Look {
    Look { base: Vec3::splat(0.42), rough: 0.9, bump: 0.12, bump_size: 0.012, ..Look::default() }
}

pub fn asphalt() -> Look {
    Look { base: Vec3::splat(0.11), rough: 0.85, bump: 0.5, bump_size: 0.006, ..Look::default() }
}

/// Shading normals of a mesh, worked out where the part is flat on the bench.
pub fn put(scene: &mut Scene, points: &[Vec3], tris: &[[u32; 3]], k: Look) -> u16 {
    scene.looks.push(k);
    let l = scene.looks.len() as u16 - 1;
    scene.normals.extend(smooth(points, tris, &vec![0; tris.len()], 32.0));
    scene.tris.extend(tris.iter().map(|t| t.map(|i| points[i as usize])));
    scene.look.extend(std::iter::repeat_n(l, tris.len()));
    l
}

/// Add one part; `worn` says how far each triangle has been strained.
pub fn part(scene: &mut Scene, points: &[Vec3], tris: &[[u32; 3]], worn: &[f32], finish: F, trim: &Trim) {
    let from = scene.look.len();
    let l = put(scene, points, tris, look(finish, trim));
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
    put(scene, &m.points, &m.tris, k);
}
