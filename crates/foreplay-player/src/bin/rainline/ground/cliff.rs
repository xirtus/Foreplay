// SPDX-License-Identifier: MPL-2.0

use super::{noise, river_x, smooth, terrain_height};
use crate::rainline::{Mesh, Vertex, scans};
use bevy_math::{Quat, Vec3};
use foreplay_core::{
    rock_forge::RockBedding,
    sdf_caves::{SdfField, extract_surface_nets_shell},
    seed_tree_pcg::SeedTreeRng,
};
use foreplay_ir::rock_recipe::{RockFormation, RockRecipe};

const START: f32 = -54.0;
const END: f32 = -16.8;

#[derive(Clone, Copy)]
struct Station {
    toe: f32,
    base: f32,
    height: f32,
}

struct Outcrop {
    stations: Vec<Station>,
    bedding: RockBedding,
}

impl Outcrop {
    fn new() -> Self {
        let mut recipe = RockRecipe::preset(RockFormation::Gneiss, 12.0, 10.0, 42059);
        recipe.bedding_strike_deg = 13.0;
        recipe.bedding_dip_deg = 15.0;
        recipe.strata_spacing_m = Some(0.78);
        recipe.structure.fold_amplitude_m = Some(0.10);

        let stations = (0..=152)
            .map(|i| {
                let z = START + (END - START) * i as f32 / 152.0;
                let toe = river_x(z) - 5.12
                    + (noise(z * 0.141, 83.0) - 0.48) * 3.5
                    + (noise(z * 0.37, 71.0) - 0.50) * 0.92;
                let taper = smooth(START, START + 6.0, z) * (1.0 - smooth(END - 8.0, END, z));
                let shelf = noise(z * 0.107, 17.31);
                let crest = 2.2 + taper * (6.5 + 5.6 * shelf + noise(z * 0.29, 6.1));
                Station {
                    toe,
                    base: terrain_height(toe - 1.8, z) - 2.2,
                    height: crest,
                }
            })
            .collect();
        Self {
            stations,
            bedding: RockBedding::from_recipe(&recipe),
        }
    }

    fn station(&self, z: f32) -> Station {
        let intervals = (self.stations.len() - 1) as f32;
        let t = ((z - START) / (END - START) * intervals).clamp(0.0, intervals);
        let i = (t.floor() as usize).min(self.stations.len() - 2);
        let a = self.stations[i];
        let b = self.stations[i + 1];
        let mix = |a: f32, b: f32| a + (b - a) * (t - i as f32);
        Station {
            toe: mix(a.toe, b.toe),
            base: mix(a.base, b.base),
            height: mix(a.height, b.height),
        }
    }
}

impl SdfField for Outcrop {
    fn sample(&self, p: Vec3) -> f32 {
        let s = self.station(p.z);
        let y = p.y - s.base;
        let t = (y / s.height).clamp(0.0, 1.0);
        let mass = noise(p.z * 0.25 - y * 0.13, y * 0.37 + 21.1) - 0.5;
        let coarse = noise(p.z * 0.62 + y * 0.39, y * 0.54 + p.x * 0.23) - 0.5;
        let grain = noise(p.z * 2.65 + p.x * 1.07, p.y * 2.4) - 0.5;
        let bed = self.bedding.sample(p);
        let erosion = noise(p.z * 0.31, y * 0.77 + 12.0);
        let ledge = (bed - 0.48).max(0.0) * (0.48 + 1.0 * erosion);

        // Map two oblique joint families through the entire face. Their
        // spacing and fade vary by bed, so cracks can end at tougher strata.
        let joint = |z: f32, spacing: f32, size: f32| {
            let warped = z / spacing + (noise(z * 0.32, 55.4) - 0.5) * 0.69;
            let distance = (warped - warped.round()).abs() * spacing;
            let open = (1.0 - distance / size).max(0.0);
            open * open
        };
        let fissure = joint(p.z - 0.34 * y, 4.7, 0.72) * (0.34 + 1.12 * erosion)
            + joint(p.z + 0.83 * y + 2.43, 8.6, 0.49) * (0.29 + 0.61 * bed);
        let panel = (p.z - 0.34 * y) * 0.29 + 0.31 * noise(p.z * 0.29, 8.2);
        let panel_id = panel.floor();
        let panel_u = panel - panel_id;
        let panel_relief = 1.95 * (noise(panel_id + 19.2, 812.0) - 0.42) + 0.62 * (panel_u - 0.5);
        let panel_edge = smooth(0.0, 0.12, panel_u) * (1.0 - smooth(0.84, 1.0, panel_u));
        let ledge_height = t + 0.14 * (noise(p.z * 0.20, 31.7) - 0.5);
        let bench = 0.99 * (1.0 - smooth(0.25, 0.33, ledge_height))
            - 0.74 * smooth(0.53, 0.61, ledge_height)
            - 1.48 * smooth(0.82, 1.0, t);
        let exposed = s.toe - 0.09 * y
            + bench
            + 2.5 * mass
            + 1.17 * coarse
            + 0.24 * grain
            + ledge
            + panel_relief * panel_edge
            - fissure;
        let top = s.height + 1.16 * mass + 0.68 * coarse + 0.75 * (p.x - s.toe).min(0.0) * t;
        let end = (START - p.z).max(p.z - END);
        let face = (p.x - exposed).max(s.toe - 10.5 - p.x);
        let floor = -y - 0.42;
        face.max(floor).max(y - top).max(end)
    }
}

pub(super) fn build(mesh: &mut Mesh) -> Result<(), String> {
    let cliff = Outcrop::new();
    let shell =
        extract_surface_nets_shell(Vec3::new(-23.9, -1.9, -55.3), [72, 66, 126], 0.31, &cliff);
    if shell.is_empty() {
        return Err("RockForge Rainline cliff field produced no surface".into());
    }
    let mut outcrop = Mesh {
        vertices: Vec::with_capacity(shell.positions.len()),
        indices: shell.indices,
    };
    for (p, normal) in shell.positions.into_iter().zip(shell.normals) {
        let bed = cliff.bedding.sample(p);
        let colony = noise(p.z * 0.89 + p.x * 0.44, p.y * 0.73);
        let stain = noise(p.z * 1.32 + p.y * 0.075, p.x * 0.55);
        let aspect = smooth(0.02, 0.81, normal.y);
        let moss = smooth(0.31, 0.73, colony * 0.68 + aspect * 0.41 + bed * 0.12);
        let mineral =
            Vec3::new(0.054, 0.056, 0.052).lerp(Vec3::new(0.181, 0.170, 0.138), 0.08 + 0.83 * bed);
        let lichen = Vec3::new(0.072, 0.097, 0.043)
            .lerp(Vec3::new(0.124, 0.137, 0.061), smooth(0.34, 0.77, colony));
        let tint = mineral.lerp(lichen, moss * 0.62) * (0.65 + 0.53 * stain);
        outcrop
            .vertices
            .push(Vertex::new(p, normal, tint.to_array(), scans::CLIFF));
    }
    outcrop.validate()?;
    println!(
        "Rainline RockForge · {} triangles in the connected outcrop",
        outcrop.indices.len() / 3
    );
    mesh.append(outcrop);
    Ok(())
}

pub(super) fn dress(mesh: &mut Mesh, ferns: &[Mesh]) {
    let mut rng = SeedTreeRng::from_seed(48127);
    let mut roots = Vec::<Vec3>::new();
    for v in &mesh.vertices {
        if v.surface != scans::CLIFF || v.normal[1] < 0.56 || v.normal[0] < 0.20 {
            continue;
        }
        let p = Vec3::from_array(v.position);
        let station_floor = terrain_height(p.x, p.z);
        if p.y < station_floor + 0.6 || p.z > -19.2 || p.y > station_floor + 8.0 {
            continue;
        }
        if rng.next_f32() < 0.93 || roots.iter().any(|q| p.distance_squared(*q) < 0.69) {
            continue;
        }
        roots.push(p);
    }
    let count = roots.len().min(64);
    for p in roots.into_iter().take(count) {
        let scale = rng.range_f32(0.52, 1.06);
        let spread = rng.range_f32(0.81, 1.20);
        let fern = &ferns[rng.next_u32() as usize % ferns.len()];
        scans::place(
            mesh,
            fern,
            p - Vec3::Y * 0.035,
            Quat::from_rotation_y(rng.range_f32(-3.14, 3.14)),
            Vec3::new(scale * spread, scale * 0.78, scale * spread),
            Vec3::new(0.78, 0.86, 0.70),
        );
    }
}
