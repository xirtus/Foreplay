// SPDX-License-Identifier: MPL-2.0
//! Compare a source-pinned garment patch through the native portable preview.

use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    error::Error,
    fs,
    path::Path,
    time::Instant,
};

use bevy_math::Vec3;
use foreplay_ir::{IrScene, IrValue};
use foreplay_persona::secondary_motion::{
    GarmentSourceVertex, SecondaryMotionProfile, TissueGarment, TissueSurface,
};
use foreplay_player::portable_persona::{PersonaClipFrame, PersonaClipPreview};
use serde::Serialize;
use serde_json::{Value, json};
use super_persona::CharacterDocument;

fn projected_gap(point: Vec3, [a, b, c]: [Vec3; 3]) -> Option<f32> {
    let ab = b - a;
    let ac = c - a;
    let cross = ab.cross(ac);
    let length = cross.length();
    if length <= 1e-10 {
        return None;
    }
    let delta = point - a;
    let uv = ab.dot(ac);
    let u = (ac.length_squared() * ab.dot(delta) - uv * ac.dot(delta)) / length.powi(2);
    let v = (ab.length_squared() * ac.dot(delta) - uv * ab.dot(delta)) / length.powi(2);
    (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001).then_some(-delta.dot(cross) / length)
}

struct DrawSampler<'a> {
    frame: &'a PersonaClipFrame,
    draw_ids: &'a BTreeMap<(usize, usize), usize>,
}

#[derive(Serialize)]
struct SurfaceSample {
    world_m: [f32; 3],
    gap_m: Option<f32>,
}

#[derive(Serialize)]
struct PatchCapture {
    triangles: Vec<[usize; 3]>,
    garment_world_m: Vec<[f32; 3]>,
    skin_triangles: Vec<[usize; 3]>,
    skin_world_m: Vec<[f32; 3]>,
    skin_samples: Vec<SurfaceSample>,
}

impl DrawSampler<'_> {
    fn point(&self, source: GarmentSourceVertex) -> Vec3 {
        let draw = &self.frame.meshes[self.draw_ids[&(source.node, source.primitive)]].0;
        draw.model_matrix
            .transform_point3(Vec3::from_array(draw.vertices[source.vertex].position))
    }

    fn sample_patch(
        &self,
        garment: &TissueGarment,
        surfaces: &[TissueSurface],
        gaps: &mut Vec<f32>,
        capture: bool,
    ) -> Option<PatchCapture> {
        let particles: Vec<_> = garment
            .particles
            .iter()
            .map(|&source| self.point(source))
            .collect();
        let triangles: Vec<_> = garment
            .triangles
            .iter()
            .map(|indices| indices.map(|index| particles[index]))
            .collect();
        let mut samples = Vec::new();
        for surface in surfaces {
            for binding in &surface.bindings {
                let point = self.point(GarmentSourceVertex {
                    node: surface.node,
                    primitive: surface.primitive,
                    vertex: binding.vertex,
                });
                let gap_m = triangles
                    .iter()
                    .filter_map(|&triangle| projected_gap(point, triangle))
                    .filter(|gap| gap.abs() <= garment.config.capture_distance_m)
                    .min_by(|a, b| a.abs().total_cmp(&b.abs()));
                if let Some(gap) = gap_m {
                    gaps.push(gap);
                }
                if capture {
                    samples.push(SurfaceSample {
                        world_m: point.to_array(),
                        gap_m,
                    });
                }
            }
        }
        capture.then(|| {
            let (skin_world_m, skin_triangles) = self.skin_region(surfaces);
            PatchCapture {
                triangles: garment.triangles.clone(),
                garment_world_m: particles
                    .into_iter()
                    .map(|point| point.to_array())
                    .collect(),
                skin_triangles,
                skin_world_m,
                skin_samples: samples,
            }
        })
    }

    fn skin_region(&self, surfaces: &[TissueSurface]) -> (Vec<[f32; 3]>, Vec<[usize; 3]>) {
        let mut positions = Vec::new();
        let mut triangles = Vec::new();
        for surface in surfaces {
            let draw = &self.frame.meshes[self.draw_ids[&(surface.node, surface.primitive)]].0;
            let bound: BTreeSet<_> = surface
                .bindings
                .iter()
                .map(|binding| binding.vertex)
                .collect();
            let mut remap = BTreeMap::new();
            for &triangle in draw.indices.as_chunks::<3>().0 {
                let vertices = triangle.map(|index| index as usize);
                if vertices.iter().any(|vertex| bound.contains(vertex)) {
                    triangles.push(vertices.map(|vertex| {
                        *remap.entry(vertex).or_insert_with(|| {
                            let index = positions.len();
                            let point = draw
                                .model_matrix
                                .transform_point3(Vec3::from_array(draw.vertices[vertex].position));
                            positions.push(point.to_array());
                            index
                        })
                    }));
                }
            }
        }
        (positions, triangles)
    }

    fn max_alias_gap(&self, garment: &TissueGarment) -> f32 {
        garment
            .transfer
            .iter()
            .map(|alias| {
                self.point(garment.particles[alias.particle])
                    .distance(self.point(GarmentSourceVertex {
                        node: alias.node,
                        primitive: alias.primitive,
                        vertex: alias.vertex,
                    }))
            })
            .fold(0.0, f32::max)
    }
}

fn quantile(values: &mut [f32], factor: f32) -> Option<f32> {
    values.sort_by(f32::total_cmp);
    values
        .get((values.len().saturating_sub(1) as f32 * factor).ceil() as usize)
        .copied()
}

fn run() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<_> = env::args().skip(1).collect();
    const USAGE: &str =
        "usage: persona_garment_benchmark SCENE.fscn TICKS [--root-pulse] [--capture-every TICKS]";
    let [scene_path, ticks, options @ ..] = arguments.as_slice() else {
        return Err(USAGE.into());
    };
    let mut root_pulse = false;
    let mut capture_every = None;
    let mut options = options.iter().map(String::as_str);
    while let Some(option) = options.next() {
        match option {
            "--root-pulse" if !root_pulse => root_pulse = true,
            "--capture-every" if capture_every.is_none() => {
                capture_every = Some(
                    options
                        .next()
                        .ok_or(USAGE)?
                        .parse::<std::num::NonZeroUsize>()?,
                );
            }
            _ => return Err(USAGE.into()),
        }
    }
    let ticks = ticks.parse::<usize>()?;
    if ticks == 0 {
        return Err("the benchmark requires at least one tick".into());
    }
    let scene_path = Path::new(scene_path);
    let scene = IrScene::from_fscn_str(&fs::read_to_string(scene_path)?)?;
    let actor = scene
        .nodes
        .values()
        .find(|node| node.properties.contains_key("persona_document"))
        .ok_or("missing source-pinned Persona")?;
    let (Some(IrValue::String(path)), Some(IrValue::I64(revision))) = (
        actor.properties.get("persona_document"),
        actor.properties.get("persona_document_revision"),
    ) else {
        return Err("expected a pinned Persona document and revision".into());
    };
    let (document, bytes, _) = CharacterDocument::read_scene_source_with_groom(
        scene_path,
        path,
        u64::try_from(*revision)?,
    )?;
    let source = foreplay_assets::parse_gltf_from_slice_checked(&bytes)?;
    let profile =
        SecondaryMotionProfile::from_glb_extras(source.as_json().extras.as_ref().map(|x| x.get()))?
            .ok_or("missing secondary motion profile")?;
    let patches: Vec<_> = profile
        .regions
        .iter()
        .filter_map(|region| {
            let close_up = region.close_up.as_ref()?;
            Some((close_up.garment.as_ref()?, close_up.surfaces.as_slice()))
        })
        .collect();
    if patches.is_empty() {
        return Err("missing reciprocal garment asset".into());
    }
    let mut modes = BTreeMap::new();
    let mut captures = BTreeMap::new();
    for quality in ["spring", "auto"] {
        let mut node = actor.clone();
        node.properties.insert(
            "persona_tissue_quality".into(),
            IrValue::String(quality.into()),
        );
        let mut preview = PersonaClipPreview::open(Some(scene_path), scene_path, &node)?;
        let draw_ids: BTreeMap<_, _> = preview
            .mesh_sources()
            .iter()
            .copied()
            .enumerate()
            .map(|(draw, key)| (key, draw))
            .collect();
        let mut advance_ms = Vec::with_capacity(ticks);
        let mut draw_ms = Vec::with_capacity(ticks);
        let mut skin_gaps = Vec::new();
        let mut peak_alias_gap_m = 0.0_f32;
        let mut active_contact_ticks = 0;
        let mut max_active_contacts = 0;
        let mut max_garment_motion_m = 0.0_f32;
        let mut max_pin_error_m = 0.0_f32;
        let mut peak_normal_impulse_n_s = 0.0_f32;
        let mut worst_probe_gap_m = None::<f32>;
        let mut captured_frames = Vec::new();
        let origin = match node.properties.get("position") {
            Some(IrValue::Vec3(origin)) => *origin,
            _ => [0.0; 3],
        };
        for tick in 1..=ticks {
            if root_pulse {
                // A smooth 100 mm forward move followed by a stationary hold.
                let u = ((tick as f32 / 120.0 - 0.25) / 0.2).clamp(0.0, 1.0);
                let shift = 0.1 * u.powi(3) * (10.0 + u * (-15.0 + u * 6.0));
                node.properties.insert(
                    "position".into(),
                    IrValue::Vec3([origin[0], origin[1], origin[2] + shift]),
                );
            }
            let start = Instant::now();
            preview.advance_for(&node, 1.0 / 120.0);
            advance_ms.push(start.elapsed().as_secs_f32() * 1_000.0);
            let start = Instant::now();
            let frame = preview.frame(&node)?;
            draw_ms.push(start.elapsed().as_secs_f32() * 1_000.0);
            let sampler = DrawSampler {
                frame: &frame,
                draw_ids: &draw_ids,
            };
            let capture = capture_every.is_some_and(|step| (tick - 1).is_multiple_of(step.get()));
            let mut captured_patches = Vec::new();
            for &(garment, surfaces) in &patches {
                captured_patches.extend(sampler.sample_patch(
                    garment,
                    surfaces,
                    &mut skin_gaps,
                    capture,
                ));
                peak_alias_gap_m = peak_alias_gap_m.max(sampler.max_alias_gap(garment));
            }
            let mut active = false;
            for cloth in preview
                .tissue_metrics()
                .into_iter()
                .filter_map(|region| region.garment)
            {
                active |= cloth.active_contacts != 0;
                max_active_contacts = max_active_contacts.max(cloth.active_contacts);
                max_garment_motion_m = max_garment_motion_m.max(cloth.max_garment_displacement_m);
                max_pin_error_m = max_pin_error_m.max(cloth.max_pin_error_m);
                peak_normal_impulse_n_s = peak_normal_impulse_n_s.max(cloth.normal_impulse_n_s);
                if let Some(gap) = cloth.minimum_gap_m {
                    worst_probe_gap_m = Some(worst_probe_gap_m.map_or(gap, |worst| worst.min(gap)));
                }
            }
            active_contact_ticks += usize::from(active);
            if capture {
                captured_frames.push(json!({
                    "tick": tick,
                    "active_contact": active,
                    "patches": captured_patches,
                }));
            }
        }
        if capture_every.is_some() {
            captures.insert(quality, captured_frames);
        }
        let visible_samples = skin_gaps.len();
        let p01_visible_gap_mm = quantile(&mut skin_gaps, 0.01).map(|gap| gap * 1000.0);
        let min_visible_gap_mm = skin_gaps.first().map(|gap| gap * 1000.0);
        let mut visible_penetration: Vec<_> = skin_gaps
            .into_iter()
            .map(|gap| (-gap).max(0.0) * 1000.0)
            .collect();
        let p99_visible_mm = quantile(&mut visible_penetration, 0.99);
        modes.insert(
            quality,
            json!({
                "advance_cpu_p95_ms": quantile(&mut advance_ms, 0.95),
                "draw_cpu_p95_ms": quantile(&mut draw_ms, 0.95),
                "active_contact_ticks": active_contact_ticks,
                "max_active_contacts": max_active_contacts,
                "max_garment_motion_mm": max_garment_motion_m * 1000.0,
                "max_garment_pin_error_mm": max_pin_error_m * 1000.0,
                "peak_normal_impulse_ns": peak_normal_impulse_n_s,
                "worst_solver_probe_gap_mm": worst_probe_gap_m.map(|gap| gap * 1000.0),
                "max_material_alias_gap_mm": peak_alias_gap_m * 1000.0,
                "rendered_body_vertex_projection_samples": visible_samples,
                "p01_sampled_rendered_gap_mm": p01_visible_gap_mm,
                "min_sampled_rendered_gap_mm": min_visible_gap_mm,
                "p99_sampled_rendered_penetration_mm": p99_visible_mm,
                "max_sampled_rendered_penetration_mm": visible_penetration.last(),
                "final_cages": preview.tissue_metrics(),
            }),
        );
    }
    let mut report: Value = json!({
        "source_sha256": document.source().sha256,
        "revision": document.revision(),
        "clip": actor.properties.get("persona_clip"),
        "ticks": ticks,
        "sample_hz": 120,
        "root_pulse": root_pulse,
        "modes": modes,
    });
    if let Some(step) = capture_every {
        report["review_capture"] = json!({
            "tick_stride": step,
            "modes": captures,
        });
    }
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    run()
}
