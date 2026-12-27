// SPDX-License-Identifier: MPL-2.0
//! Render real PNG visual proof for **Cows eat the grass down** and **Plants through a year**.
//!
//! Builds a 16×12 cell meadow (`cell_m = 0.16`, centered at origin) backed by
//! `foreplay_ground::GroundMap` + `foreplay_nature::PatchField`, populated with
//! `GrassPatch::grow(...)` posed via `GrassPose::with_sward(cell.flora_sample())`.

#[path = "botanical_gallery/gpu.rs"]
mod gpu;

use bevy_math::{Vec2, Vec3};
use foreplay_flora::{
    grass::{GrassLod, GrassPatch, GrassPose, GrassSpecies},
    plant_lod::PlantSurfaceVertex as Vertex,
};
use foreplay_ground::GroundMap;
use foreplay_nature::{BiteReceipt, MouthKernel, PatchEnv, PatchField, PlantHealth};
use gpu::{Gpu, View};
use std::{env, error::Error, f32::consts::TAU, fs, path::Path};

const NX: usize = 16;
const NZ: usize = 12;
const CELL_M: f32 = 0.16;
const CORNER_XZ: [f32; 2] = [-(NX as f32) * CELL_M * 0.5, -(NZ as f32) * CELL_M * 0.5];
const NATURAL_HEIGHT_M: f32 = 0.24;
const BULK_DENSITY_KG_M3: f32 = 2.5;
const TUFTS_PER_CELL: usize = 5;
const SUBDIV: usize = 4;
const WIDTH: u32 = 960;
const HEIGHT: u32 = 540;
const DUNG_MOUND_THRESHOLD: f32 = 0.35;
const SKIRT_DROP_M: f32 = 0.055;
const SEED: u64 = 0x5EED_C0DE_2026_1227;

const DROUGHT_VIEW: View = View {
    target: Vec3::new(0.0, 0.06, 0.0),
    radius: 0.66,
    direction: Vec3::new(0.08, 0.16, 1.0),
};

const GRAZE_VIEW: View = View {
    target: Vec3::new(0.0, 0.05, 0.08),
    radius: 0.52,
    direction: Vec3::new(0.10, 0.19, 1.0),
};

#[derive(Default)]
struct SceneMesh {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
}

impl SceneMesh {
    fn push_vertex(&mut self, position: Vec3, normal: Vec3, color: Vec3, transmission: f32) -> u32 {
        let index = self.vertices.len() as u32;
        self.vertices.push(Vertex {
            position: position.to_array(),
            normal: normal.normalize_or(Vec3::Y).to_array(),
            color: color.clamp(Vec3::ZERO, Vec3::ONE).to_array(),
            transmission,
        });
        index
    }

    fn push_tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend([a, b, c]);
    }

    fn push_quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.indices.extend([a, b, c, a, c, d]);
    }
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

struct MeadowTuft {
    cell_x: usize,
    cell_z: usize,
    origin: Vec3,
    patch: GrassPatch,
}

fn generate_tufts(seed: u64) -> Vec<MeadowTuft> {
    let mut rng = Rng(seed);
    let mut tufts = Vec::with_capacity(NX * NZ * TUFTS_PER_CELL);
    let sub_coords = [
        (0.22_f32, 0.22_f32),
        (0.76, 0.24),
        (0.50, 0.50),
        (0.24, 0.76),
        (0.77, 0.75),
    ];
    for z in 0..NZ {
        for x in 0..NX {
            let base_x = CORNER_XZ[0] + x as f32 * CELL_M;
            let base_z = CORNER_XZ[1] + z as f32 * CELL_M;
            for &(ux, uz) in &sub_coords {
                let ox = base_x + (ux + rng.range(-0.12, 0.12)).clamp(0.06, 0.94) * CELL_M;
                let oz = base_z + (uz + rng.range(-0.12, 0.12)).clamp(0.06, 0.94) * CELL_M;
                let pick = rng.unit();
                let species = if pick < 0.70 {
                    GrassSpecies::RedFescue
                } else if pick < 0.93 {
                    GrassSpecies::KentuckyBluegrass
                } else {
                    GrassSpecies::TuftedHairGrass
                };
                let tuft_seed = rng.next_u64();
                tufts.push(MeadowTuft {
                    cell_x: x,
                    cell_z: z,
                    origin: Vec3::new(ox, 0.0, oz),
                    patch: GrassPatch::grow(species, tuft_seed),
                });
            }
        }
    }
    tufts
}

fn sample_bilinear_cell(patches: &PatchField, world_xz: Vec2) -> (f32, f32, f32) {
    let fx = ((world_xz.x - CORNER_XZ[0]) / CELL_M - 0.5).clamp(0.0, (NX - 1) as f32);
    let fz = ((world_xz.y - CORNER_XZ[1]) / CELL_M - 0.5).clamp(0.0, (NZ - 1) as f32);
    let x0 = fx.floor() as usize;
    let z0 = fz.floor() as usize;
    let x1 = (x0 + 1).min(NX - 1);
    let z1 = (z0 + 1).min(NZ - 1);
    let tx = fx - x0 as f32;
    let tz = fz - z0 as f32;

    let mix_cell = |c: &foreplay_nature::PatchState| (c.soil_water, c.brown, c.dung_kg_m2);
    let a = mix_cell(patches.cell(x0, z0));
    let b = mix_cell(patches.cell(x1, z0));
    let c = mix_cell(patches.cell(x0, z1));
    let d = mix_cell(patches.cell(x1, z1));

    let lerp = |u: f32, v: f32, t: f32| u + (v - u) * t;
    let lerp3 = |p: (f32, f32, f32), q: (f32, f32, f32), t: f32| {
        (lerp(p.0, q.0, t), lerp(p.1, q.1, t), lerp(p.2, q.2, t))
    };
    lerp3(lerp3(a, b, tx), lerp3(c, d, tx), tz)
}

fn ground_color(soil_water: f32, brown: f32, dung_kg_m2: f32, world_xz: Vec2) -> Vec3 {
    let dry_soil = Vec3::new(0.225, 0.172, 0.104);
    let wet_soil = Vec3::new(0.056, 0.041, 0.022);
    let straw_litter = Vec3::new(0.185, 0.128, 0.052);
    let dung_stain = Vec3::new(0.042, 0.025, 0.011);

    let micro = ((world_xz.x * 37.3 + world_xz.y * 53.7).sin() * 0.5 + 0.5) * 0.08 - 0.04;
    // Wet soil darkens quickly as soon as dry pores absorb initial irrigation/rain.
    let wetness = soil_water.clamp(0.0, 1.0).powf(0.55);
    let base = dry_soil.lerp(wet_soil, wetness);
    let littered = base.lerp(straw_litter, (brown * 0.58).clamp(0.0, 0.65));
    let stained = littered.lerp(dung_stain, (dung_kg_m2 / 2.2).clamp(0.0, 0.85));
    (stained * (1.0 + micro)).clamp(Vec3::ZERO, Vec3::ONE)
}

fn dung_bump_y(world_xz: Vec2, dung_kg_m2: f32) -> f32 {
    if dung_kg_m2 <= DUNG_MOUND_THRESHOLD {
        return 0.0;
    }
    let excess = (dung_kg_m2 - DUNG_MOUND_THRESHOLD).min(6.0);
    let ripple = 1.0 + 0.08 * (world_xz.x * 46.0).sin() * (world_xz.y * 41.0).cos();
    (0.012 * (excess / 1.5).sqrt() * ripple).clamp(0.0, 0.028)
}

fn add_dung_pat_dome(mesh: &mut SceneMesh, center: Vec2, radius_m: f32, height_m: f32) {
    let rings = 8usize;
    let segs = 24usize;
    let base_color = Vec3::new(0.068, 0.041, 0.017);
    let crest_color = Vec3::new(0.095, 0.059, 0.025);
    let rim_color = Vec3::new(0.044, 0.027, 0.011);

    let profile = |r: f32, theta: f32| -> (Vec3, Vec3) {
        let wobble = 1.0 + 0.09 * (theta * 3.0 + 0.4).sin() + 0.05 * (theta * 5.0 - 0.8).cos();
        let rad = radius_m * r * wobble;
        // Layered cow-pat dome with a gentle concentric spiral coil on top.
        let dome = (1.0 - r * r).max(0.0).powf(0.65);
        let coil = 0.14 * (r * 13.0 + theta * 0.35).cos() * (1.0 - r * 0.5).max(0.0);
        let y = (dome + coil.max(-0.08) * (1.0 - r)).max(0.0) * height_m;
        let pos = Vec3::new(center.x + rad * theta.cos(), y, center.y + rad * theta.sin());
        let col = if r < 0.45 {
            crest_color.lerp(base_color, r / 0.45)
        } else {
            base_color.lerp(rim_color, ((r - 0.45) / 0.55).clamp(0.0, 1.0))
        };
        (pos, col)
    };

    let (apex_pos, apex_col) = profile(0.0, 0.0);
    let apex_idx = mesh.push_vertex(apex_pos, Vec3::Y, apex_col, 0.0);

    let mut ring_indices: Vec<Vec<u32>> = Vec::with_capacity(rings);
    for ri in 1..=rings {
        let r = ri as f32 / rings as f32;
        let mut row = Vec::with_capacity(segs);
        for si in 0..segs {
            let theta = si as f32 / segs as f32 * TAU;
            let (p, col) = profile(r, theta);
            let dr = 0.04;
            let dt = 0.08;
            let (pr, _) = profile((r + dr).min(1.0), theta);
            let (pm, _) = profile((r - dr).max(0.0), theta);
            let (pt, _) = profile(r, theta + dt);
            let (ptm, _) = profile(r, theta - dt);
            let normal = (pt - ptm).cross(pr - pm).normalize_or(Vec3::Y);
            let normal = if normal.y < 0.0 { -normal } else { normal };
            row.push(mesh.push_vertex(p, normal, col, 0.0));
        }
        ring_indices.push(row);
    }

    for si in 0..segs {
        let next = (si + 1) % segs;
        mesh.push_tri(apex_idx, ring_indices[0][next], ring_indices[0][si]);
    }
    for ri in 0..rings - 1 {
        for si in 0..segs {
            let next = (si + 1) % segs;
            mesh.push_quad(
                ring_indices[ri][si],
                ring_indices[ri][next],
                ring_indices[ri + 1][next],
                ring_indices[ri + 1][si],
            );
        }
    }
}

fn add_ground_slab(mesh: &mut SceneMesh, patches: &PatchField) {
    let gx = NX * SUBDIV;
    let gz = NZ * SUBDIV;
    let width_m = NX as f32 * CELL_M;
    let depth_m = NZ as f32 * CELL_M;
    let dx = width_m / gx as f32;
    let dz = depth_m / gz as f32;

    let mut heights = vec![0.0_f32; (gx + 1) * (gz + 1)];
    let mut colors = vec![Vec3::ZERO; (gx + 1) * (gz + 1)];
    for iz in 0..=gz {
        let wz = CORNER_XZ[1] + iz as f32 * dz;
        for ix in 0..=gx {
            let wx = CORNER_XZ[0] + ix as f32 * dx;
            let xz = Vec2::new(wx, wz);
            let (soil_water, brown, dung) = sample_bilinear_cell(patches, xz);
            let idx = iz * (gx + 1) + ix;
            heights[idx] = dung_bump_y(xz, dung) - 0.002;
            colors[idx] = ground_color(soil_water, brown, dung, xz);
        }
    }

    let mut top = vec![0u32; (gx + 1) * (gz + 1)];
    for iz in 0..=gz {
        let wz = CORNER_XZ[1] + iz as f32 * dz;
        for ix in 0..=gx {
            let wx = CORNER_XZ[0] + ix as f32 * dx;
            let idx = iz * (gx + 1) + ix;
            let hl = heights[iz * (gx + 1) + ix.saturating_sub(1)];
            let hr = heights[iz * (gx + 1) + (ix + 1).min(gx)];
            let hd = heights[iz.saturating_sub(1) * (gx + 1) + ix];
            let hu = heights[(iz + 1).min(gz) * (gx + 1) + ix];
            let normal = Vec3::new(hl - hr, 2.0 * dx, hd - hu).normalize_or(Vec3::Y);
            // transmission = 0.0 tells scene.wgsl to use vertex pigment verbatim.
            top[idx] = mesh.push_vertex(Vec3::new(wx, heights[idx], wz), normal, colors[idx], 0.0);
        }
    }

    for iz in 0..gz {
        for ix in 0..gx {
            let a = top[iz * (gx + 1) + ix];
            let b = top[iz * (gx + 1) + ix + 1];
            let c = top[(iz + 1) * (gx + 1) + ix + 1];
            let d = top[(iz + 1) * (gx + 1) + ix];
            mesh.push_quad(a, d, c, b);
        }
    }

    // Add a thin soil cross-section skirt around the 4 edges so the meadow reads as a diorama cut.
    let add_skirt = |mesh: &mut SceneMesh, edge: Vec<(usize, usize)>, normal: Vec3| {
        let mut upper = Vec::with_capacity(edge.len());
        let mut lower = Vec::with_capacity(edge.len());
        for (ix, iz) in edge {
            let wx = CORNER_XZ[0] + ix as f32 * dx;
            let wz = CORNER_XZ[1] + iz as f32 * dz;
            let idx = iz * (gx + 1) + ix;
            let top_col = colors[idx] * 0.78;
            let bot_col = Vec3::new(0.028, 0.021, 0.013);
            upper.push(mesh.push_vertex(Vec3::new(wx, heights[idx], wz), normal, top_col, 0.0));
            lower.push(mesh.push_vertex(Vec3::new(wx, -SKIRT_DROP_M, wz), normal, bot_col, 0.0));
        }
        for i in 0..upper.len() - 1 {
            mesh.push_quad(upper[i], upper[i + 1], lower[i + 1], lower[i]);
        }
    };
    add_skirt(mesh, (0..=gx).map(|ix| (ix, gz)).collect(), Vec3::Z);
    add_skirt(mesh, (0..=gx).rev().map(|ix| (ix, 0)).collect(), -Vec3::Z);
    add_skirt(mesh, (0..=gz).map(|iz| (gx, iz)).collect(), Vec3::X);
    add_skirt(mesh, (0..=gz).rev().map(|iz| (0, iz)).collect(), -Vec3::X);
}

fn build_scene_mesh(tufts: &[MeadowTuft], patches: &PatchField) -> (SceneMesh, u32) {
    let mut mesh = SceneMesh::default();

    // Collect dung pat centers on local peaks exceeding threshold so tufts don't pierce the pat.
    let mut pats: Vec<(Vec2, f32, f32)> = Vec::new();
    for z in 0..NZ {
        for x in 0..NX {
            let dung = patches.cell(x, z).dung_kg_m2;
            if dung <= DUNG_MOUND_THRESHOLD {
                continue;
            }
            let mut is_peak = true;
            for dz in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dz == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    let nz = z as isize + dz;
                    if (0..NX as isize).contains(&nx) && (0..NZ as isize).contains(&nz) {
                        let neighbor = patches.cell(nx as usize, nz as usize).dung_kg_m2;
                        if neighbor > dung {
                            is_peak = false;
                        }
                    }
                }
            }
            if is_peak {
                let center = patches.center_of(x, z);
                let radius = (0.11 + (dung - DUNG_MOUND_THRESHOLD) * 0.002).clamp(0.11, 0.145);
                let height = (0.028 + (dung - DUNG_MOUND_THRESHOLD) * 0.0008).clamp(0.028, 0.040);
                pats.push((center, radius, height));
            }
        }
    }

    // Grass blades first so they cast shadows in `0..plant_indices`.
    for tuft in tufts {
        let tuft_xz = Vec2::new(tuft.origin.x, tuft.origin.z);
        if pats
            .iter()
            .any(|&(c, r, _)| tuft_xz.distance(c) < r * 0.92)
        {
            continue;
        }
        let sample = patches.cell(tuft.cell_x, tuft.cell_z).flora_sample();
        let pose = GrassPose {
            origin_m: tuft.origin,
            ..Default::default()
        }
        .with_sward(sample);
        let grass = tuft.patch.mesh(GrassLod::Near, pose);
        let base = mesh.vertices.len() as u32;
        mesh.vertices.extend(grass.vertices.into_iter().map(|v| Vertex {
            position: v.position,
            normal: v.normal,
            color: v.color,
            transmission: v.translucency,
        }));
        mesh.indices.extend(grass.indices.into_iter().map(|i| base + i));
    }

    // Add sculpted dung pat dome mounds on top of the cleared peak cells.
    for &(center, radius, height) in &pats {
        add_dung_pat_dome(&mut mesh, center, radius, height);
    }

    let plant_indices = mesh.indices.len() as u32;
    add_ground_slab(&mut mesh, patches);
    (mesh, plant_indices)
}

fn render_shot(
    gpu: &Gpu,
    tufts: &[MeadowTuft],
    patches: &PatchField,
    view: View,
    out_path: &Path,
) -> Result<(usize, usize), Box<dyn Error>> {
    let (scene, plant_indices) = build_scene_mesh(tufts, patches);
    let image = gpu.capture(
        &scene.vertices,
        &scene.indices,
        plant_indices,
        &[],
        view,
        WIDTH,
        HEIGHT,
    )?;
    image.save(out_path)?;
    Ok((scene.vertices.len(), scene.indices.len() / 3))
}

fn total_sward_mass_kg(patches: &PatchField) -> f32 {
    let cell_area = CELL_M * CELL_M;
    let mut sum = 0.0_f32;
    for z in 0..NZ {
        for x in 0..NX {
            sum += patches.cell(x, z).grass_height_m * cell_area * BULK_DENSITY_KG_M3;
        }
    }
    sum
}

fn run_graze_swath(
    gpu: &Gpu,
    tufts: &[MeadowTuft],
    out_dir: &Path,
) -> Result<(), Box<dyn Error>> {
    let mut ground = GroundMap::new([NX, NZ], CELL_M, CORNER_XZ);
    let mut patches = PatchField::matching(&ground, NATURAL_HEIGHT_M);
    let initial_kg = total_sward_mass_kg(&patches);

    // Swept swath of overlapping MouthKernel::cow bites running cleanly down the meadow center.
    let mut total_removed = 0.0_f32;
    let mut total_swallowed = 0.0_f32;
    let mut total_dropped = 0.0_f32;
    let mut tip_sum = 0.0_f32;
    let mut last_receipt: Option<BiteReceipt> = None;
    let mut bites = 0u32;

    for offset_x in [-0.22_f32, -0.07, 0.08, 0.22] {
        for step in 0..22 {
            let t = step as f32 / 21.0;
            let z = -0.88 + t * 1.76;
            let sway = 0.06 * (t * std::f32::consts::PI * 1.2 - 0.4).sin();
            let center = Vec2::new(sway + offset_x, z);
            let kernel = MouthKernel::cow(center, NATURAL_HEIGHT_M);
            let r = patches.apply_mouth_bite(1, 100, &kernel, BULK_DENSITY_KG_M3, &mut ground);
            total_removed += r.removed_kg;
            total_swallowed += r.swallowed_kg;
            total_dropped += r.dropped_kg;
            tip_sum += r.torn_tip_fraction;
            last_receipt = Some(r);
            bites += 1;
        }
    }
    // Second cow bite pass along the inner trough to deepen the grazed channel & torn tips.
    for offset_x in [-0.11_f32, 0.0, 0.11] {
        for step in 0..18 {
            let t = step as f32 / 17.0;
            let z = -0.84 + t * 1.68;
            let sway = 0.06 * (t * std::f32::consts::PI * 1.2 - 0.4).sin();
            let center = Vec2::new(sway + offset_x, z);
            let current_h = NATURAL_HEIGHT_M * 0.45;
            let kernel = MouthKernel::cow(center, current_h);
            let r = patches.apply_mouth_bite(1, 100, &kernel, BULK_DENSITY_KG_M3, &mut ground);
            total_removed += r.removed_kg;
            total_swallowed += r.swallowed_kg;
            total_dropped += r.dropped_kg;
            tip_sum += r.torn_tip_fraction;
            last_receipt = Some(r);
            bites += 1;
        }
    }

    // One fresh cow dung pat deposited cleanly inside the foreground portion of the grazed swath.
    let pat_pos = Vec2::new(0.06, 0.38);
    let dung_accepted = patches.deposit_dung(pat_pos, 0.20, 1.15);
    let peak_dung = (0..NZ)
        .flat_map(|z| (0..NX).map(move |x| (x, z)))
        .map(|(x, z)| patches.cell(x, z).dung_kg_m2)
        .fold(0.0_f32, f32::max);

    let remaining_kg = last_receipt.map_or(initial_kg, |r| r.remaining_source_kg);
    let mass_residual = (initial_kg - (remaining_kg + total_removed)).abs();
    let receipt_residual = (total_removed - (total_swallowed + total_dropped)).abs();

    let path = out_dir.join("meadow-graze-swath.png");
    let (verts, tris) = render_shot(gpu, tufts, &patches, GRAZE_VIEW, &path)?;
    println!(
        "[graze] {} ({verts} verts, {tris} tris) | bites={bites} initial={initial_kg:.4}kg \
         removed={total_removed:.4}kg swallowed={total_swallowed:.4}kg dropped={total_dropped:.4}kg \
         remaining={remaining_kg:.4}kg mean_torn_tip={:.3} residual_src={mass_residual:.6}kg \
         residual_bite={receipt_residual:.6}kg | dung_accepted={dung_accepted:.4}kg \
         total_dung_kg={:.4}kg peak_dung={peak_dung:.2}kg/m2",
        path.display(),
        tip_sum / bites as f32,
        patches.total_dung_kg(),
    );
    Ok(())
}

fn health_label(h: PlantHealth) -> &'static str {
    match h {
        PlantHealth::Thriving => "Thriving",
        PlantHealth::Stopped => "Stopped",
        PlantHealth::Drooping => "Drooping",
        PlantHealth::Browning => "Browning",
        PlantHealth::Dead => "Dead",
    }
}

fn run_drought_series(
    gpu: &Gpu,
    tufts: &[MeadowTuft],
    out_dir: &Path,
) -> Result<(), Box<dyn Error>> {
    let mut ground = GroundMap::new([NX, NZ], CELL_M, CORNER_XZ);
    let mut patches = PatchField::matching(&ground, NATURAL_HEIGHT_M);
    // Match `shared_contracts.rs` drought initial soil moisture so 120 h dry lands at ~27% RWC.
    for z in 0..NZ {
        for x in 0..NX {
            patches.cell_mut(x, z).soil_water = 0.30;
        }
    }

    // 0 -> 120 h: left half irrigated (x < 8), right half dry (x >= 8).
    for _ in 0..120 {
        patches.step(
            3_600.0,
            |x, _, _| PatchEnv {
                irrigated: x < 8,
                ..PatchEnv::default()
            },
            &mut ground,
        );
    }

    let left_120 = *patches.cell(2, 6);
    let right_120 = *patches.cell(12, 6);
    let path_120 = out_dir.join("meadow-drought-120h.png");
    let (v120, t120) = render_shot(gpu, tufts, &patches, DROUGHT_VIEW, &path_120)?;
    println!(
        "[drought-120h] {} ({v120} verts, {t120} tris) | left(irr): rwc={:.3} droop={:.3} sen={:.3} {} \
         | right(dry): rwc={:.3} droop={:.3} sen={:.3} dry_h={:.1} {}",
        path_120.display(),
        left_120.leaf_rwc,
        left_120.droop,
        left_120.brown,
        health_label(left_120.health),
        right_120.leaf_rwc,
        right_120.droop,
        right_120.brown,
        right_120.dry_hours,
        health_label(right_120.health),
    );

    // Clone before rewatering for the doomed 260 h branch.
    let mut doomed_patches = patches.clone();
    let mut doomed_ground = ground.clone();

    // 120 -> 128 h: rewater the entire meadow (right half recovers to ~92% RWC).
    for _ in 0..8 {
        patches.step(
            3_600.0,
            |_, _, _| PatchEnv {
                irrigated: true,
                ..PatchEnv::default()
            },
            &mut ground,
        );
    }
    let left_128 = *patches.cell(2, 6);
    let right_128 = *patches.cell(12, 6);
    let path_128 = out_dir.join("meadow-drought-128h-rewater.png");
    let (v128, t128) = render_shot(gpu, tufts, &patches, DROUGHT_VIEW, &path_128)?;
    println!(
        "[drought-128h] {} ({v128} verts, {t128} tris) | left(irr): rwc={:.3} droop={:.3} sen={:.3} {} \
         | right(rewater): rwc={:.3} droop={:.3} sen={:.3} {}",
        path_128.display(),
        left_128.leaf_rwc,
        left_128.droop,
        left_128.brown,
        health_label(left_128.health),
        right_128.leaf_rwc,
        right_128.droop,
        right_128.brown,
        health_label(right_128.health),
    );

    // 120 -> 260 h: keep left half irrigated, right half dry past fatal threshold (senescence == 1.0).
    for _ in 120..260 {
        doomed_patches.step(
            3_600.0,
            |x, _, _| PatchEnv {
                irrigated: x < 8,
                ..PatchEnv::default()
            },
            &mut doomed_ground,
        );
    }
    let left_260 = *doomed_patches.cell(2, 6);
    let right_260 = *doomed_patches.cell(12, 6);
    let path_260 = out_dir.join("meadow-drought-260h-dead.png");
    let (v260, t260) = render_shot(gpu, tufts, &doomed_patches, DROUGHT_VIEW, &path_260)?;
    println!(
        "[drought-260h] {} ({v260} verts, {t260} tris) | left(irr): rwc={:.3} droop={:.3} sen={:.3} {} \
         | right(dead): rwc={:.3} droop={:.3} sen={:.3} dry_h={:.1} {}",
        path_260.display(),
        left_260.leaf_rwc,
        left_260.droop,
        left_260.brown,
        health_label(left_260.health),
        right_260.leaf_rwc,
        right_260.droop,
        right_260.brown,
        right_260.dry_hours,
        health_label(right_260.health),
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let out_dir = env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/amok-w7-shots/meadow".to_string());
    let out_path = Path::new(&out_dir);
    fs::create_dir_all(out_path)?;

    let gpu = Gpu::new()?;
    println!("adapter: {}", gpu.adapter);
    let tufts = generate_tufts(SEED);
    run_graze_swath(&gpu, &tufts, out_path)?;
    run_drought_series(&gpu, &tufts, out_path)?;
    Ok(())
}
