// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Replay supported body builds through the existing Jiggle solver and write
//! bone-relative skin offsets. Millimetres in the CSV are simulation outputs.

use bevy_math::Vec3;
use foreplay_anatomy::pose::{Affine, bone_index};
use foreplay_people::{
    Jiggle, JiggleDrive, MotionLibrary, Mover, Person, PersonRecipe, Style, basis::Basis,
};
use std::io::{self, Write};

const PATCH_SIZE: usize = 16;
const DT: f32 = 1.0 / 60.0;
const SPEED: f32 = 1.25;
const WARMUP_FRAMES: usize = 120;
const TOTAL_FRAMES: usize = 360;

struct Patch {
    name: &'static str,
    bone: &'static str,
    vertices: [usize; PATCH_SIZE],
}

fn patches(basis: &Basis) -> [Patch; 4] {
    let joint = |name| {
        Vec3::from_array(
            basis.joint_rest[basis.joints.iter().position(|j| j.name == name).unwrap()],
        )
    };
    let hip = joint("l_upleg");
    let shoulder = joint("l_uparm");
    let knee = joint("l_lowleg");
    let up = shoulder.y - hip.y;
    let thigh_y = hip.y + 0.37 * (knee.y - hip.y);
    [
        ("abdomen", "sacrum", [0.0, hip.y + 0.34 * up, 1.0]),
        ("gluteal", "sacrum", [hip.x, hip.y - 0.04 * up, -1.0]),
        (
            "outer_thigh",
            "femur.L",
            [hip.x + hip.x.signum() * 0.35, thigh_y, hip.z],
        ),
        ("front_thigh", "femur.L", [hip.x, thigh_y, 1.0]),
    ]
    .map(|(name, bone, point)| {
        // The y/sidedness slice confines the extreme coordinates to the
        // anatomical neighborhood. The same topological IDs survive the
        // change of build, so the comparison follows homologous patches.
        let point = Vec3::from_array(point);
        let mut candidates: Vec<_> = basis
            .base
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                (p[1] - point.y).abs() < 0.045
                    && match name {
                        "abdomen" => p[0].abs() < 0.036,
                        "outer_thigh" => p[0] * hip.x > 0.0 && (p[2] - hip.z).abs() < 0.12,
                        _ => (p[0] - hip.x).abs() < 0.050,
                    }
            })
            .map(|(i, p)| (Vec3::from_array(*p).distance_squared(point), i))
            .collect();
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        assert!(
            candidates.len() >= PATCH_SIZE,
            "insufficient vertices for {name}"
        );
        Patch {
            name,
            bone,
            vertices: std::array::from_fn(|i| candidates[i].1),
        }
    })
}

/// Welded bone matrices have a rigid rotation. Its transpose expresses a
/// world-space displacement in the pelvis or thigh coordinates.
fn local_offset(matrix: &Affine, delta: Vec3) -> Vec3 {
    Vec3::from_array(std::array::from_fn(|i| {
        Vec3::new(matrix[0][i], matrix[1][i], matrix[2][i]).dot(delta)
    }))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let library = MotionLibrary::own(&Style::relaxed());
    let patches = patches(Basis::builtin());
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(
        output,
        "build,mass_kg,patch,frame,time_s,mean_depth_mm,mean_frequency_hz,lateral_mm,vertical_mm,front_mm,surface_rms_mm"
    )?;

    for (sex, height, masses) in [
        ("female", 1.66, [55.0, 72.0, 105.0]),
        ("male", 1.78, [62.0, 81.0, 121.0]),
    ] {
        for mass in masses {
            let recipe = if sex == "female" {
                PersonRecipe::woman(0, height, mass)
            } else {
                PersonRecipe::man(0, height, mass)
            };
            let person = Person::new(&PersonRecipe {
                variety: 0.0,
                ..recipe
            })?;
            let mut jiggle = Jiggle::new(&person)?;
            let mut mover = Mover::new(&library, &person, [0.0; 3], 0.0)
                .ok_or("the walking library does not support this rig")?;
            let bones = patches
                .each_ref()
                .map(|p| bone_index(&person.anatomy, p.bone).unwrap());
            let build = patches.each_ref().map(|patch| {
                let depth = patch.vertices.iter().map(|&v| jiggle.fat()[v]).sum::<f32>();
                let hz = patch
                    .vertices
                    .iter()
                    .map(|&v| jiggle.frequency(v))
                    .sum::<f32>();
                (1000.0 * depth / PATCH_SIZE as f32, hz / PATCH_SIZE as f32)
            });
            for frame in 0..TOTAL_FRAMES {
                let t = frame as f32 * DT;
                mover.follow([0.0, 0.0, t * SPEED], 0.0, [0.0, 0.0, SPEED], DT);
                let mats = person.bone_matrices(&mover.pose(0.0))?;
                let skin = person.skin(&mats);
                let posed = jiggle.step(&mats, &skin, &JiggleDrive::default(), DT);
                if frame < WARMUP_FRAMES {
                    continue;
                }
                for (index, patch) in patches.iter().enumerate() {
                    let mut offset = Vec3::ZERO;
                    let mut squares = 0.0;
                    for &v in &patch.vertices {
                        let delta = Vec3::from_array(posed[v]) - Vec3::from_array(skin[v]);
                        offset += local_offset(&mats[bones[index]], delta);
                        squares += delta.length_squared();
                    }
                    let [x, y, z] = (offset * (1000.0 / PATCH_SIZE as f32)).to_array();
                    let rms = 1000.0 * (squares / PATCH_SIZE as f32).sqrt();
                    let (depth, hz) = build[index];
                    writeln!(
                        output,
                        "{sex},{mass:.0},{},{frame},{t:.4},{depth:.4},{hz:.4},{x:.4},{y:.4},{z:.4},{rms:.4}",
                        patch.name
                    )?;
                }
            }
        }
    }
    output.flush()?;
    Ok(())
}
