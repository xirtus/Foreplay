// SPDX-License-Identifier: MPL-2.0
//! How our people walk, as one loop of pictures.

use bevy_math::{Affine3A, Vec3};
use foreplay_people::{MotionLibrary, Mover, Person, Style};

use crate::render::Res;

/// One loop of somebody's walk.
#[derive(Default)]
pub struct Gait {
    /// The skin for every picture, 24 a second, on the spot.
    pub steps: Vec<Vec<[f32; 3]>>,
    /// Where the skull has gone from rest in each.
    pub heads: Vec<Affine3A>,
    /// How far the loop carries them (m).
    pub stride: f32,
}

/// A bone matrix of the body.
pub fn affine(m: &[[f32; 4]; 3]) -> Affine3A {
    Affine3A::from_cols_array_2d(&[0, 1, 2, 3].map(|c| [0, 1, 2].map(|r| m[r][c])))
}

/// The bone that carries face and hair.
pub fn skull(p: &Person) -> Res<usize> {
    Ok((0..p.anatomy.bones().len()).find(|&i| p.anatomy.bone_name(i) == Some("skull")).ok_or("no skull")?)
}

/// Steady steps, with the feet held to the ground by the motion library.
pub fn gait(p: &Person, name: &str, index: usize) -> Res<Gait> {
    let skull = skull(p)?;
    let (mut steps, mut heads) = (Vec::new(), Vec::new());
    let beat = 25 + index % 3;
    let pace = 1.32 + 0.05 * index as f32;
    let library = MotionLibrary::own(&Style { walk_speed: pace, stride_s: beat as f32 / 24.0, ..if index % 2 == 0 { Style::confident() } else { Style::default() } });
    let v = pace * p.height_m / 1.75;
    let mut m = Mover::new(&library, p, [0.0; 3], 0.0).ok_or("no legs to walk on")?;
    for k in 1..=96 {
        m.follow([0.0, 0.0, v * k as f32 / 24.0], 0.0, [0.0, 0.0, v], 1.0 / 24.0);
    }
    for k in 97..=97 + 170 {
        let z = v * k as f32 / 24.0;
        m.follow([0.0, 0.0, z], 0.0, [0.0, 0.0, v], 1.0 / 24.0);
        let bones = p.bone_matrices(&m.pose(0.0))?;
        let mut skin = p.skin(&bones);
        skin.iter_mut().for_each(|q| q[2] -= z);
        steps.push(skin);
        heads.push(Affine3A::from_translation(Vec3::new(0.0, 0.0, -z)) * affine(&bones[skull]));
    }
    let miss = |a: usize, n: usize| steps[a].iter().zip(&steps[a + n]).step_by(23).map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b))).sum::<f32>() * 23.0 / steps[0].len() as f32;
    let (from, best) = (0..130usize).flat_map(|a| (20..=34usize).map(move |n| (a, n))).min_by(|a, b| miss(a.0, a.1).total_cmp(&miss(b.0, b.1))).unwrap_or((0, beat));
    println!("{name}: loop of {best} pictures, {:.1} mm off where it closes", miss(from, best) * 1e3);
    // what is left over is spread over the loop
    let (head, tail) = (steps[from].clone(), steps[from + best].clone());
    let [x, y, z, ..] = p.anatomy.bones()[skull].head;
    let joint = Vec3::new(x, y, z);
    let nod = heads[from].transform_point3(joint) - heads[from + best].transform_point3(joint);
    steps.drain(..from);
    heads.drain(..from);
    steps.truncate(best);
    heads.truncate(best);
    for (k, (skin, skull)) in steps.iter_mut().zip(&mut heads).enumerate() {
        let f = k as f32 / best as f32;
        for ((q, a), b) in skin.iter_mut().zip(&head).zip(&tail) {
            (0..3).for_each(|c| q[c] += (a[c] - b[c]) * f);
        }
        *skull = Affine3A::from_translation(nod * f) * *skull;
    }
    Ok(Gait { steps, heads, stride: v * best as f32 / 24.0 })
}
