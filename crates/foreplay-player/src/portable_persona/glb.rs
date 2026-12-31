use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    sync::Arc,
};

use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_assets::glb::{GlbPrimitiveMode, GlbSkin, load_glb_or_gltf_bytes};
use foreplay_persona::body_controls::{
    BodyControlEvaluation, BodyControlState, evaluate_body_controls_with_attachment,
};
use foreplay_persona::body_controls_base::BodyControlBaseMesh;
use foreplay_persona::secondary_motion::{GarmentSourceVertex, SecondaryMotionProfile};
use foreplay_render::{HardwareDrawItem3D, HardwareVertex3D, ImportedImage, ImportedPbrTextures};

use super::{
    PersonaDraw, PortableTake,
    animation::{PoseClip, SampledPose},
    secondary_motion::{ActorPlacement, GarmentMorph, GarmentSkinVertex, SecondaryMotion},
};

struct Part {
    draw: PersonaDraw,
    source: (usize, usize),
    rest_bounds: (Vec3, Vec3),
    animated: Option<AnimatedPart>,
    authored_scalp: bool,
    /// Authored ChaosCloth/Tina garment draw; used for G5-4 contact offsets.
    cloth: bool,
    /// Eye edge (tear line) strip: outlines the lid opening for lashes and brows.
    eye_edge: bool,
}

#[derive(Debug)]
struct AnimatedPart {
    node: usize,
    skin: Option<(usize, SkinWeights)>,
    local_positions: Vec<Vec3>,
    local_normals: Option<Vec<[f32; 3]>>,
    /// Procedural eyeballs keep the authored cornea normals on the
    /// recessed iris, so the highlight stays on the clear dome.
    keep_normals: bool,
    take_morphs: Vec<TakeMorph>,
}

#[derive(Debug)]
struct TakeMorph {
    name: String,
    baseline: f32,
    min: f32,
    max: f32,
    deltas: Vec<(usize, Vec3)>,
}

/// How far the lids rest toward a blink (0 open, 1 shut). A relaxed upper lid
/// covers the top 1 to 2 mm of the iris. `FOREPLAY_PERSONA_LID_REST` overrides.
fn lid_rest() -> f32 {
    std::env::var("FOREPLAY_PERSONA_LID_REST")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .filter(|value| value.is_finite())
        .map_or(LID_REST, |value| value.clamp(0.0, 1.0))
}

const LID_REST: f32 = 0.16;
/// Rest of the jaw shape: closes the 0.4 mm gap between Tina's resting lips.
const JAW_REST: f32 = -0.02;
/// Wet pink flesh of the lid margin and the inner corner.
const LID_FLESH: [f32; 3] = [0.46, 0.15, 0.13];
/// The tear line and corner cartilage lie in the skin's own surface; this far
/// behind it they only show where the skin is open.
const STRIP_DEPTH_M: f32 = 0.0008;
/// Skin this close to the tear line is margin; it is skin again at the outer
/// distance.
const MARGIN_INNER_M: f32 = 0.0004;
const MARGIN_OUTER_M: f32 = 0.0018;

/// Pink the head skin along the tear line and in the inner eye corner. The
/// head texture is plain skin colour there, so the corner read as a hole
/// patched with cheek.
fn wet_lid_margins(parts: &mut [Part]) {
    let edge: Vec<Vec3> = parts
        .iter()
        .filter(|part| part.eye_edge)
        .flat_map(|part| part.draw.item.vertices.iter())
        .map(|vertex| Vec3::from_array(vertex.position))
        .collect();
    let Some(&first) = edge.first() else { return };
    let (min, max) = edge.iter().fold((first, first), |(min, max), &p| (min.min(p), max.max(p)));
    let reach = Vec3::splat(MARGIN_OUTER_M);
    for part in parts.iter_mut().filter(|part| part.authored_scalp) {
        for vertex in &mut part.draw.item.vertices {
            let point = Vec3::from_array(vertex.position);
            if point.cmplt(min - reach).any() || point.cmpgt(max + reach).any() {
                continue;
            }
            let near = edge.iter().map(|p| p.distance(point)).fold(f32::INFINITY, f32::min);
            let t = ((MARGIN_OUTER_M - near) / (MARGIN_OUTER_M - MARGIN_INNER_M)).clamp(0.0, 1.0);
            let amount = t * t * (3.0 - 2.0 * t);
            for (channel, flesh) in vertex.color.iter_mut().zip(LID_FLESH) {
                *channel *= 1.0 + (flesh / LID_FLESH[0] - 1.0) * amount * 0.5;
            }
        }
    }
}

/// Left and right mouth corners: the outermost places where points that touch
/// at rest part when the jaw opens.
fn find_mouth_corners(positions: &[Vec3], jaw: &[[f32; 3]]) -> Vec<Vec3> {
    let moved = |index: usize| Vec3::from_array(jaw[index]).length();
    let most = (0..positions.len()).map(moved).fold(0.0, f32::max);
    if most <= 0.0 {
        return Vec::new();
    }
    let cell = |p: Vec3| (p / 0.001).round().as_ivec3();
    let mut cells: std::collections::HashMap<_, (f32, f32)> = std::collections::HashMap::new();
    for (index, &point) in positions.iter().enumerate() {
        let amount = moved(index);
        let range = cells.entry(cell(point)).or_insert((amount, amount));
        *range = (range.0.min(amount), range.1.max(amount));
    }
    let lips = || {
        positions.iter().copied().filter(|&point| {
            cells.get(&cell(point)).is_some_and(|range| range.1 - range.0 > most * 0.2)
        })
    };
    let left = lips().min_by(|a, b| a.x.total_cmp(&b.x));
    let right = lips().max_by(|a, b| a.x.total_cmp(&b.x));
    left.into_iter().chain(right).collect()
}

/// Evens out the shading around `centres`. The mouth corners carry small
/// bumps that a fine normal map hides; without one they read as lumps.
fn soften_normals(positions: &[Vec3], normals: &mut [[f32; 3]], centres: &[Vec3]) {
    const REACH_M: f32 = 0.014;
    const BLUR_M: f32 = 0.004;
    for &centre in centres {
        let near: Vec<usize> = (0..positions.len())
            .filter(|&i| positions[i].distance(centre) < REACH_M + 2.0 * BLUR_M && normals[i][2] > 0.0)
            .collect();
        let softened: Vec<(usize, Vec3)> = near
            .iter()
            .filter(|&&i| positions[i].distance(centre) < REACH_M)
            .map(|&i| {
                let sum: Vec3 = near
                    .iter()
                    .map(|&k| {
                        let d = positions[i].distance(positions[k]) / BLUR_M;
                        Vec3::from_array(normals[k]) * (-d * d).exp()
                    })
                    .sum();
                let t = 1.0 - positions[i].distance(centre) / REACH_M;
                // Only the skin outside the corner; the lips keep their edge.
                let outside = positions[i].x.abs() - centre.x.abs();
                let amount = (t * 2.0).min(1.0) * ((outside + 0.003) / 0.004).clamp(0.0, 1.0);
                let own = Vec3::from_array(normals[i]);
                (i, own.lerp(sum.normalize_or(own), amount).normalize_or(own))
            })
            .collect();
        for (i, normal) in softened {
            normals[i] = normal.to_array();
        }
    }
}

fn garment_driver(
    part: &Part,
    skins: &[GlbSkin],
    source: GarmentSourceVertex,
) -> Result<GarmentSkinVertex, String> {
    let part = part
        .animated
        .as_ref()
        .ok_or("missing garment animation source")?;
    let influences = part
        .skin
        .as_ref()
        .map_or_else(Vec::new, |(index, weights)| {
            let skin = &skins[*index];
            let inverse = skin.inverse_bind_mat4s();
            weights.0[source.vertex]
                .iter()
                .map(|&(joint, weight)| (skin.joints[joint], inverse[joint], weight))
                .collect()
        });
    let morphs = part
        .take_morphs
        .iter()
        .filter_map(|morph| {
            let index = morph
                .deltas
                .binary_search_by_key(&source.vertex, |(index, _)| *index)
                .ok()?;
            Some(GarmentMorph {
                name: morph.name.clone(),
                baseline: morph.baseline,
                min: morph.min,
                max: morph.max,
                delta: morph.deltas[index].1,
            })
        })
        .collect();
    Ok(GarmentSkinVertex {
        node: part.node,
        local: part.local_positions[source.vertex],
        influences,
        morphs,
    })
}

#[derive(Debug)]
pub(super) enum PlaybackPose {
    Clip(PoseClip),
    Rest(SampledPose),
}

#[derive(Debug)]
pub(super) struct Playback {
    pose: PlaybackPose,
    parts: Vec<Option<AnimatedPart>>,
    center: Vec3,
    height: f32,
    baseline_waist: f32,
    secondary_motion: Option<SecondaryMotion>,
}

impl Playback {
    pub(super) fn close_up_work(&self) -> u32 {
        self.secondary_motion
            .as_ref()
            .map_or(0, SecondaryMotion::close_up_work)
    }

    pub(super) fn tissue_quality(&self) -> Option<super::PersonaTissueQuality> {
        self.secondary_motion.as_ref().map(SecondaryMotion::quality)
    }

    pub(super) fn set_tissue_quality(&mut self, request: Option<bool>, camera_cut: bool) {
        if let Some(motion) = &mut self.secondary_motion {
            motion.set_quality(request, camera_cut);
        }
    }

    pub(super) fn tissue_metrics(&self) -> Vec<super::PersonaTissueMetrics> {
        self.secondary_motion
            .as_ref()
            .map_or_else(Vec::new, SecondaryMotion::tissue_metrics)
    }

    pub(super) fn clip_name(&self) -> Option<&str> {
        match &self.pose {
            PlaybackPose::Clip(clip) => Some(clip.name()),
            PlaybackPose::Rest(_) => None,
        }
    }

    pub(super) fn sample(&self, elapsed: f64) -> Option<SampledPose> {
        match &self.pose {
            PlaybackPose::Clip(clip) => Some(clip.sample(elapsed)),
            PlaybackPose::Rest(_) => None,
        }
    }

    pub(super) fn advance_secondary_motion(
        &mut self,
        elapsed: f64,
        placement: Option<ActorPlacement>,
        take: Option<&PortableTake>,
    ) {
        if let Some(motion) = &mut self.secondary_motion {
            if let Some(placement) = placement {
                motion.advance(&self.pose, elapsed, placement, take);
            } else {
                motion.reset();
            }
        }
    }

    fn apply_secondary_motion(&self, index: usize, item: &mut HardwareDrawItem3D) {
        if let Some(affected) = self
            .secondary_motion
            .as_ref()
            .and_then(|motion| motion.apply_to_draw(index, item))
        {
            affected.recompute(item);
        }
    }

    pub(super) fn deform(
        &self,
        index: usize,
        pose: Option<&SampledPose>,
        take: Option<&BTreeMap<String, f32>>,
        waist: f32,
        item: &mut HardwareDrawItem3D,
    ) {
        let Some(part) = &self.parts[index] else {
            self.apply_secondary_motion(index, item);
            return;
        };
        let mut morphed: Option<Vec<Vec3>> = None;
        if let Some(take) = take {
            for morph in &part.take_morphs {
                let difference = take[&morph.name].clamp(morph.min, morph.max) - morph.baseline;
                if difference != 0.0 && !morph.deltas.is_empty() {
                    let positions = morphed.get_or_insert_with(|| part.local_positions.clone());
                    for &(vertex, delta) in &morph.deltas {
                        positions[vertex] += difference * delta;
                    }
                }
            }
        }
        let pose = match (&self.pose, pose) {
            (_, Some(pose)) => pose,
            (PlaybackPose::Rest(pose), None) => {
                if morphed.is_none() && waist == self.baseline_waist {
                    self.apply_secondary_motion(index, item);
                    return;
                }
                pose
            }
            (PlaybackPose::Clip(_), None) => return,
        };
        let local_positions = morphed.as_deref().unwrap_or(&part.local_positions);
        let mesh_world = pose.world[part.node];
        let transforms = part
            .skin
            .as_ref()
            .map(|(skin, weights)| weights.transforms(&pose.palettes[*skin], mesh_world));
        for (index, (vertex, &local)) in item.vertices.iter_mut().zip(local_positions).enumerate() {
            let matrix = transforms
                .as_ref()
                .map_or(mesh_world, |transforms| transforms[index]);
            let point = matrix.transform_point3(local);
            if point.is_finite() {
                vertex.position = normalize_position(point, self.center, self.height, waist);
            }
            if let Some(normals) = &part.local_normals {
                vertex.normal = world_normal(normals[index], matrix).to_array();
            }
        }
        let secondary_normals = self
            .secondary_motion
            .as_ref()
            .and_then(|motion| motion.apply_to_draw(index, item));
        if !part.keep_normals
            && (waist != 0.0 || part.local_normals.is_none() || morphed.is_some())
        {
            recompute_normals(item);
        } else if let Some(affected) = secondary_normals {
            affected.recompute(item);
        }
    }
}

/// The evaluated canonical MHR body primitive and where it lives in the
/// (possibly multi-mesh) source GLB.
#[derive(Debug)]
struct AppliedBodyControls {
    base: BodyControlBaseMesh,
    evaluation: BodyControlEvaluation,
    mesh_index: usize,
    primitive_index: usize,
    /// Skin shared by the canonical body node, when it is skinned. Other
    /// primitives on that same skin get the approximate displacement transfer.
    skin_index: Option<usize>,
    /// Skin-sharing attachment primitives evaluated through the same prepared
    /// body-control field as the canonical body (any GLB, no digest gate).
    fitted_attachments: Vec<AppliedAttachment>,
    /// Normalized skin-weight influences of the canonical body vertices,
    /// consumed by the fallback skin-weight guided garment anchor transfer.
    body_skin: Vec<Vec<(usize, f32)>>,
}

#[derive(Debug)]
struct AppliedAttachment {
    mesh_index: usize,
    primitive_index: usize,
    rest: Vec<Vec3>,
    fitted: Vec<Vec3>,
}

#[derive(Clone, Copy, Debug)]
struct AttachmentSpan {
    mesh_index: usize,
    primitive_index: usize,
    start: usize,
    len: usize,
}

#[derive(Debug)]
pub(super) struct Staged {
    pub(super) draws: Vec<PersonaDraw>,
    pub(super) draw_sources: Vec<(usize, usize)>,
    /// Indices into `draws` of the authored cloth draws, in source order
    /// (Tina top then shorts). Used for the G5-4 global cloth-offset order.
    pub(super) cloth_draws: Vec<usize>,
    /// Indices into `draws` of the eye edge (tear line) draws.
    pub(super) eye_edge_draws: Vec<usize>,
    pub(super) playback: Option<Playback>,
    pub(super) source_skins: usize,
    pub(super) source_clips: usize,
    pub(super) take_morphs: BTreeSet<String>,
    pub(super) scalp: Option<Scalp>,
    /// `(moved_vertices, max_displacement_m)` of the applied body-control
    /// evaluation, if the document attached a `body_controls` snapshot.
    pub(super) body_control_summary: Option<(usize, f32)>,
    /// Exactly the `evaluate_body_controls` output for the canonical MHR
    /// body primitive, before Player staging normalization, morphs, skinning
    /// or animation. `None` when the document has no `body_controls`.
    pub(super) body_control_rest_positions: Option<Vec<Vec3>>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Scalp {
    pub(super) draw: usize,
    pub(super) center: Vec3,
    pub(super) height: f32,
}

struct MaterialMaps {
    pbr: Option<Arc<ImportedPbrTextures>>,
    mask: Option<(u32, u32, Vec<u8>)>,
}

#[cfg(test)]
pub(super) fn stage(
    bytes: &[u8],
    controls: &mut BTreeMap<String, f32>,
    applied: &mut BTreeSet<String>,
    waist: f32,
    selected_clip: Option<(&str, bool)>,
    take: Option<&BTreeMap<String, f32>>,
    groom_attached: bool,
) -> Result<Staged, String> {
    stage_with_quality(
        bytes,
        controls,
        applied,
        waist,
        selected_clip,
        take,
        groom_attached,
        true,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_with_quality(
    bytes: &[u8],
    controls: &mut BTreeMap<String, f32>,
    applied: &mut BTreeSet<String>,
    waist: f32,
    selected_clip: Option<(&str, bool)>,
    take: Option<&BTreeMap<String, f32>>,
    groom_attached: bool,
    use_close_up: bool,
    body_controls: Option<&BodyControlState>,
) -> Result<Staged, String> {
    let asset = load_glb_or_gltf_bytes(bytes).map_err(|error| error.to_string())?;
    let selected_clip = selected_clip
        .map(|(name, looping)| PoseClip::select(&asset, name, looping))
        .transpose()?;
    let gltf = foreplay_assets::parse_gltf_from_slice_checked(bytes)
        .map_err(|error| error.to_string())?;
    let secondary_profile = SecondaryMotionProfile::from_glb_extras(
        gltf.as_json().extras.as_ref().map(|extras| extras.get()),
    )?;
    let coupled_parts: BTreeSet<_> = secondary_profile
        .as_ref()
        .filter(|_| use_close_up)
        .into_iter()
        .flat_map(|profile| &profile.regions)
        .filter_map(|region| {
            region
                .close_up
                .as_ref()
                .filter(|cage| cage.garment.is_some())
        })
        .flat_map(|cage| {
            cage.surfaces
                .iter()
                .map(|surface| (surface.node, surface.primitive))
                .chain(cage.garment.iter().flat_map(|garment| {
                    garment
                        .draw_vertices()
                        .map(|(_, source)| (source.node, source.primitive))
                }))
        })
        .collect();
    let bin = gltf
        .blob
        .as_deref()
        .ok_or("GLB is missing embedded geometry")?;
    let mats = gltf
        .materials()
        .map(|material| material_maps(material, &gltf.document, bin))
        .collect::<Vec<_>>();
    let world = asset.compute_node_world_matrices();
    let scene = asset
        .default_scene
        .or_else(|| (!asset.scenes.is_empty()).then_some(0));
    let active = scene.map(|index| {
        let mut active = BTreeSet::new();
        let mut pending = asset.scenes[index].root_nodes.clone();
        while let Some(index) = pending.pop() {
            if active.insert(index) {
                pending.extend(&asset.nodes[index].children);
            }
        }
        active
    });
    // Resolve the one documented body base before touching the per-primitive
    // stage. `None` keeps the entire legacy path (and its byte-for-byte
    // geometry) unchanged.
    let mut body_control_summary = None;
    let body_control = body_controls
        .map(|state| -> Result<AppliedBodyControls, String> {
            let located = BodyControlBaseMesh::find_documented_mhr_starter(bytes)
                .map_err(|error| format!("body_controls: {error}"))?
                .ok_or(
                    "body_controls require a canonical MHR Full Body Starter body primitive \
                     (POSITION and index digests must match the starter)",
                )?;
            let skin_index = asset.nodes.iter().find_map(|node| {
                (node.mesh_index == Some(located.mesh_index) && node.skin_index.is_some())
                    .then_some(node.skin_index)
                    .flatten()
            });
            // Every rendered primitive on the canonical body's skin is an
            // attachment. Batch their rest positions into one prepared-field
            // evaluation (the same field the body uses). This replaces the
            // previous exact-Studio-Shorts-digest gate: any multi-mesh GLB
            // with the canonical body gets the clean attachment path.
            let mut spans: Vec<AttachmentSpan> = Vec::new();
            let mut combined: Vec<Vec3> = Vec::new();
            if let Some(skin) = skin_index {
                let mut seen = BTreeSet::new();
                for node in &asset.nodes {
                    if active
                        .as_ref()
                        .is_some_and(|members| !members.contains(&node.index))
                    {
                        continue;
                    }
                    if node.skin_index != Some(skin) {
                        continue;
                    }
                    let Some(mesh_index) = node.mesh_index else {
                        continue;
                    };
                    for (primitive_index, primitive) in
                        asset.meshes[mesh_index].primitives.iter().enumerate()
                    {
                        if mesh_index == located.mesh_index
                            && primitive_index == located.primitive_index
                        {
                            continue;
                        }
                        if primitive.mode != GlbPrimitiveMode::Triangles
                            || primitive.positions.is_empty()
                            || !seen.insert((mesh_index, primitive_index))
                        {
                            continue;
                        }
                        let start = combined.len();
                        combined.extend(primitive.positions.iter().copied().map(Vec3::from_array));
                        spans.push(AttachmentSpan {
                            mesh_index,
                            primitive_index,
                            start,
                            len: primitive.positions.len(),
                        });
                    }
                }
            }
            let (evaluation, fitted) = evaluate_body_controls_with_attachment(
                located.base.body_control_base(),
                state,
                &combined,
            )
            .map_err(|error| format!("body_controls: {error}"))?;
            body_control_summary = Some((evaluation.moved_vertices, evaluation.max_displacement_m));
            let fitted_attachments = spans
                .iter()
                .map(|span| AppliedAttachment {
                    mesh_index: span.mesh_index,
                    primitive_index: span.primitive_index,
                    rest: combined[span.start..span.start + span.len].to_vec(),
                    fitted: fitted[span.start..span.start + span.len].to_vec(),
                })
                .collect();
            let body_skin = normalized_skin_pairs(
                &asset.meshes[located.mesh_index].primitives[located.primitive_index],
            );
            Ok(AppliedBodyControls {
                base: located.base,
                evaluation,
                mesh_index: located.mesh_index,
                primitive_index: located.primitive_index,
                skin_index,
                fitted_attachments,
                body_skin,
            })
        })
        .transpose()?;
    let mut parts = Vec::new();
    let mut take_morphs = BTreeSet::new();
    for (node, source) in asset.nodes.iter().zip(gltf.nodes()) {
        if active
            .as_ref()
            .is_some_and(|members| !members.contains(&node.index))
        {
            continue;
        }
        let Some(mesh_index) = node.mesh_index else {
            continue;
        };
        let Some(source_mesh) = source.mesh() else {
            continue;
        };
        let mesh = &asset.meshes[mesh_index];
        let authored = source
            .weights()
            .or_else(|| source_mesh.weights())
            .unwrap_or_default();
        let names = source_mesh
            .extras()
            .as_ref()
            .and_then(|extras| serde_json::from_str::<serde_json::Value>(extras.get()).ok());
        let mesh_world = world[node.index];
        let palette = node
            .skin_index
            .map(|index| skin_palette(&asset.skins[index], &world))
            .transpose()?;
        for (primitive_index, (primitive, source_primitive)) in mesh
            .primitives
            .iter()
            .zip(source_mesh.primitives())
            .enumerate()
        {
            if primitive.mode != GlbPrimitiveMode::Triangles || primitive.positions.is_empty() {
                continue;
            }
            let reader = source_primitive.reader(|buffer| (buffer.index() == 0).then_some(bin));
            let mut indices = primitive
                .indices
                .clone()
                .unwrap_or_else(|| (0..primitive.positions.len() as u32).collect());
            if indices.len() % 3 != 0
                || indices
                    .iter()
                    .any(|&index| index as usize >= primitive.positions.len())
            {
                return Err("invalid triangle indices in Persona source".into());
            }
            let mut positions = primitive
                .positions
                .iter()
                .copied()
                .map(Vec3::from_array)
                .collect::<Vec<_>>();
            let weights = palette
                .as_ref()
                .map(|palette| skin_weights(&source_primitive, bin, palette.len(), positions.len()))
                .transpose()?;
            // `rest` stays the neutral (default morph) shape so the staging
            // center/height normalization does not cancel the body-control
            // stature change. The evaluated body-control vertices replace the
            // rest positions before morph deltas, transforms and skinning.
            let mut rest = positions.clone();
            let mut deformed = false;
            if let Some(body) = &body_control {
                if mesh_index == body.mesh_index && primitive_index == body.primitive_index {
                    // The canonical MHR body primitive: apply the exact
                    // body-control evaluation.
                    if positions.len() != body.base.vertex_count()
                        || positions.as_slice() != body.base.rest_vertices()
                    {
                        return Err(
                            "body_controls: the canonical MHR body primitive differs between \
                             the GLB readers"
                                .into(),
                        );
                    }
                    deformed |= body.base.rest_vertices() != body.evaluation.vertices.as_slice();
                    positions.clone_from(&body.evaluation.vertices);
                } else if let Some(attachment) = body.fitted_attachments.iter().find(|attachment| {
                    attachment.mesh_index == mesh_index
                        && attachment.primitive_index == primitive_index
                }) {
                    if positions != attachment.rest {
                        return Err(
                            "body_controls: a prepared-field attachment primitive differs \
                             in rest positions between the GLB readers"
                                .into(),
                        );
                    }
                    deformed |= positions != attachment.fitted;
                    positions.clone_from(&attachment.fitted);
                } else if body.evaluation.moved_vertices > 0
                    && body.skin_index.is_some()
                    && node.skin_index == body.skin_index
                {
                    // Fallback for a skin-sharing primitive that was not part
                    // of the prepared-field batch: blend the nearest
                    // skin-compatible body anchor displacements.
                    let empty_skin;
                    let target_skin: &[Vec<(usize, f32)>] = match &weights {
                        Some(weights) => &weights.0,
                        None => {
                            empty_skin = vec![Vec::new(); positions.len()];
                            &empty_skin
                        }
                    };
                    let displacements = body.base.skin_weighted_vertex_displacements(
                        &body.evaluation,
                        &positions,
                        target_skin,
                        &body.body_skin,
                    )?;
                    deformed |= displacements
                        .iter()
                        .any(|&displacement| displacement != Vec3::ZERO);
                    for (position, displacement) in positions.iter_mut().zip(&displacements) {
                        *position += *displacement;
                    }
                }
            }
            let mut part_morphs = Vec::new();
            let mut mouth_corners = Vec::new();
            for (index, (deltas, _, _)) in reader.read_morph_targets().enumerate() {
                let Some(deltas) = deltas else { continue };
                if deltas.len() != positions.len() {
                    return Err("morph target vertex count differs from its base mesh".into());
                }
                let name = names
                    .as_ref()
                    .and_then(|names| names["targetNames"][index].as_str())
                    .map_or_else(|| format!("Morph {}", index + 1), str::to_owned);
                let default = authored.get(index).copied().unwrap_or_default();
                let (key, control) = super_persona::authored_morph_control(&name, default);
                let weight = controls.get_mut(&key).map_or(default, |weight| {
                    *weight = weight.clamp(control.min, control.max);
                    applied.insert(key.clone());
                    *weight
                });
                deformed |= weight != default;
                // A character made with wide-open lids looks startled, so the
                // blink shape starts a little way down. The jaw starts a
                // touch closed, or teeth show between resting lips.
                let shape_rest = match key.as_str() {
                    "face/blink_both" if default == 0.0 => lid_rest(),
                    "face/jaw_open" if default == 0.0 => JAW_REST,
                    _ => 0.0,
                };
                if key == "face/jaw_open" {
                    mouth_corners = find_mouth_corners(&positions, &deltas.clone().collect::<Vec<_>>());
                }
                let mut take_morph = take.filter(|frame| frame.contains_key(&key)).map(|_| {
                    take_morphs.insert(key.clone());
                    TakeMorph {
                        name: key,
                        baseline: weight,
                        min: control.min,
                        max: control.max,
                        deltas: Vec::new(),
                    }
                });
                for (index, ((point, rest), delta)) in
                    positions.iter_mut().zip(&mut rest).zip(deltas).enumerate()
                {
                    let delta = Vec3::from_array(delta);
                    *point += delta * shape_rest;
                    let delta = delta * (1.0 - shape_rest);
                    *point += delta * weight;
                    *rest += delta * default;
                    if delta != Vec3::ZERO
                        && let Some(morph) = &mut take_morph
                    {
                        morph.deltas.push((index, delta));
                    }
                }
                if let Some(morph) = take_morph {
                    part_morphs.push(morph);
                }
            }
            // Shared procedural eyes: the imported eyeball's iris is pushed
            // back behind the cornea, see eyes::recess_iris.
            let procedural_eyeball = super::eyes::procedural_eyes_enabled()
                && source_primitive
                    .extras()
                    .as_ref()
                    .and_then(|extras| serde_json::from_str::<serde_json::Value>(extras.get()).ok())
                    .and_then(|extras| extras["sourceMeshName"].as_str().and_then(super::eyes::eyeball_side))
                    .is_some();
            let strip = super::eyes::procedural_eyes_enabled()
                && source_primitive
                    .extras()
                    .as_ref()
                    .is_some_and(|extras| {
                        extras.get().contains("\"eyeEdge") || extras.get().contains("\"cartilage")
                    });
            if strip {
                for point in positions.iter_mut().chain(&mut rest) {
                    point.z -= STRIP_DEPTH_M;
                }
            }
            if procedural_eyeball {
                // Normals stay the authored ones (the cornea's), so the
                // light and its highlight still read as on the clear dome.
                super::eyes::recess_iris(&mut positions, &mut rest, &primitive.uvs);
            }
            let transforms =
                if let Some((weights, palette)) = weights.as_ref().zip(palette.as_ref()) {
                    weights.transforms(palette, mesh_world)
                } else {
                    vec![mesh_world; positions.len()]
                };
            let has_authored_normals =
                (!deformed || procedural_eyeball) && primitive.normals.len() == positions.len();
            let can_deform = selected_clip.is_some()
                || !part_morphs.is_empty()
                || take.is_some_and(|frame| frame.contains_key("body/waist"))
                || coupled_parts.contains(&(node.index, source_primitive.index()));
            let mut authored_normals = primitive.normals.clone();
            if has_authored_normals {
                soften_normals(&positions, &mut authored_normals, &mouth_corners);
            }
            let animated = can_deform.then(|| AnimatedPart {
                node: node.index,
                skin: node.skin_index.zip(weights),
                local_positions: positions.clone(),
                local_normals: has_authored_normals.then(|| authored_normals.clone()),
                keep_normals: procedural_eyeball && has_authored_normals,
                take_morphs: part_morphs,
            });
            let mut rest_bounds = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
            for ((point, rest), transform) in positions.iter_mut().zip(rest).zip(&transforms) {
                *point = transform.transform_point3(*point);
                let neutral = transform.transform_point3(rest);
                if !point.is_finite() || !neutral.is_finite() {
                    return Err("non-finite Persona source position".into());
                }
                rest_bounds = (rest_bounds.0.min(neutral), rest_bounds.1.max(neutral));
            }
            let normals = if !has_authored_normals {
                foreplay_persona::face_library::mesh_normals(&positions, &indices)
            } else {
                authored_normals
                    .iter()
                    .zip(transforms)
                    .map(|(&normal, transform)| world_normal(normal, transform))
                    .collect()
            };
            let colors = reader
                .read_colors(0)
                .map(|colors| colors.into_rgba_f32().collect::<Vec<_>>())
                .unwrap_or_default();
            let vertices: Vec<HardwareVertex3D> = positions
                .into_iter()
                .enumerate()
                .map(|(i, position)| HardwareVertex3D {
                    position: position.to_array(),
                    normal: normals[i].to_array(),
                    uv: primitive.uvs.get(i).copied().unwrap_or_default(),
                    color: colors.get(i).copied().unwrap_or([1.0; 4]),
                    ..Default::default()
                })
                .collect();
            let material = source_primitive.material();
            let pbr = material.pbr_metallic_roughness();
            let imported = material.index().map(|index| &mats[index]);
            if material.alpha_mode() == gltf::material::AlphaMode::Mask {
                let cutoff = material.alpha_cutoff().unwrap_or(0.5);
                indices = indices
                    .chunks_exact(3)
                    .filter(|triangle| {
                        let uv = triangle
                            .iter()
                            .map(|&vertex| {
                                Vec2::from_array(
                                    primitive
                                        .uvs
                                        .get(vertex as usize)
                                        .copied()
                                        .unwrap_or_default(),
                                )
                            })
                            .sum::<Vec2>()
                            / 3.0;
                        let vertex_alpha = triangle
                            .iter()
                            .map(|&vertex| {
                                colors.get(vertex as usize).map_or(1.0, |color| color[3])
                            })
                            .sum::<f32>()
                            / 3.0;
                        let texture_alpha = imported.and_then(|maps| maps.mask.as_ref()).map_or(
                            1.0,
                            |(w, h, mask)| {
                                let x = (uv.x.rem_euclid(1.0) * *w as f32) as usize;
                                let y = (uv.y.rem_euclid(1.0) * *h as f32) as usize;
                                f32::from(
                                    mask[y.min(*h as usize - 1) * *w as usize
                                        + x.min(*w as usize - 1)],
                                ) / 255.0
                            },
                        );
                        vertex_alpha * texture_alpha * pbr.base_color_factor()[3] >= cutoff
                    })
                    .flatten()
                    .copied()
                    .collect();
                if indices.is_empty() {
                    continue;
                }
            }
            let mut maps = imported.and_then(|material| material.pbr.clone());
            let source_mesh_name = source_primitive
                .extras()
                .as_ref()
                .and_then(|extras| serde_json::from_str::<serde_json::Value>(extras.get()).ok())
                .and_then(|extras| extras["sourceMeshName"].as_str().map(str::to_owned))
                .or_else(|| source.name().map(str::to_owned))
                .or_else(|| node.name.clone());
            let authored_scalp =
                groom_attached && source_mesh_name.as_deref() == Some("head_lod0_mesh");
            // The eye edge (tear line) is exported metallic 1.0; it is wet
            // skin, not metal.
            // Head and body skin scatter light under the surface; without it
            // Tina's skin rendered like opaque plastic, with hard blue shadow
            // edges under the nose and lumpy-looking mouth corners.
            let skin = source_mesh_name
                .as_deref()
                .is_some_and(|name| name == "head_lod0_mesh" || name == "body_lod0_mesh");
            let eye_edge = source_mesh_name
                .as_deref()
                .is_some_and(|name| name.starts_with("eyeEdge"));
            // Eyeballs get the shared procedural eyes (foreplay-eyes) in
            // place of the imported painted iris.
            let eyeball = source_mesh_name
                .as_deref()
                .and_then(super::eyes::eyeball_side)
                .filter(|_| super::eyes::procedural_eyes_enabled());
            if let Some(left) = eyeball {
                maps = Some(super::eyes::eyeball_maps(left));
            }
            // The tear line is a see-through film in the source. Drawn solid
            // it cut in and out of the skin as broken lavender slivers, so it
            // takes the wet pink of the lid margin it lies on.
            let tear_flesh = eye_edge && super::eyes::procedural_eyes_enabled();
            if tear_flesh {
                maps = None;
            }
            // Head parts exported with no material fall back to glTF's
            // default (white, metallic 1.0), which mirrors the sky: the eye
            // corner cartilage then shows as broken white-blue slivers and
            // the teeth as chrome. Give them their real surfaces.
            let [r, g, b] = LID_FLESH;
            let unmaterialled: Option<([f32; 4], f32)> = (material.index().is_none() || tear_flesh)
                .then(|| match source_mesh_name.as_deref() {
                    Some(name) if name.starts_with("cartilage") => {
                        Some(([r, g, b, 1.0], 0.35))
                    }
                    Some(_) if tear_flesh => Some(([r, g, b, 1.0], 0.35)),
                    Some(name) if name.starts_with("teeth") => {
                        Some(([0.80, 0.75, 0.66, 1.0], 0.30))
                    }
                    _ => None,
                })
                .flatten();
            let cloth = source_mesh_name.as_deref().is_some_and(|name| {
                name.starts_with("ChaosClothAsset_") || name.starts_with("Tina ")
            });
            parts.push(Part {
                rest_bounds,
                animated,
                authored_scalp,
                cloth,
                eye_edge,
                source: (node.index, source_primitive.index()),
                draw: PersonaDraw {
                    maps,
                    sss_strength: if skin { skin_sss_strength() } else { 0.0 },
                    item: HardwareDrawItem3D {
                        vertices,
                        indices,
                        model_matrix: Mat4::IDENTITY,
                        albedo_color: unmaterialled
                            .map_or(pbr.base_color_factor(), |(albedo, _)| albedo),
                        roughness: if eyeball.is_some() {
                            1.0
                        } else {
                            unmaterialled.map_or(pbr.roughness_factor(), |(_, roughness)| roughness)
                        },
                        metallic: if eye_edge || eyeball.is_some() || unmaterialled.is_some() {
                            0.0
                        } else {
                            pbr.metallic_factor()
                        },
                        emission: material.emissive_factor(),
                        skin_palette_index: None,
                        cast_shadows: material.alpha_mode() != gltf::material::AlphaMode::Blend,
                    },
                },
            });
        }
    }
    let (minimum, maximum) = parts.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(minimum, maximum), part| {
            (
                minimum.min(part.rest_bounds.0),
                maximum.max(part.rest_bounds.1),
            )
        },
    );
    let height = maximum.y - minimum.y;
    if !height.is_finite() || height <= 1e-5 {
        return Err("Persona source has no upright triangle geometry".into());
    }
    let center = (minimum + maximum) * 0.5;
    let secondary_motion = secondary_profile
        .map(|profile| {
            let bindings: BTreeMap<_, _> = parts
                .iter()
                .enumerate()
                .map(|(draw, part)| (part.source, (draw, part.draw.item.vertices.len())))
                .collect();
            let joints: BTreeSet<_> = asset
                .nodes
                .iter()
                .filter(|node| {
                    active
                        .as_ref()
                        .is_none_or(|active| active.contains(&node.index))
                })
                .filter_map(|node| node.skin_index)
                .flat_map(|skin| asset.skins[skin].joints.iter().copied())
                .collect();
            profile.validate_bindings(
                |node| {
                    active.as_ref().is_none_or(|active| active.contains(&node))
                        && joints.contains(&node)
                },
                |node, primitive| bindings.get(&(node, primitive)).map(|&(_, count)| count),
            )?;
            SecondaryMotion::new(
                profile,
                selected_clip.as_ref(),
                center,
                height,
                parts.iter().map(|part| part.draw.item.indices.as_slice()),
                |node, primitive| bindings[&(node, primitive)].0,
                use_close_up,
                &world,
                waist,
                |source| {
                    garment_driver(
                        &parts[bindings[&(source.node, source.primitive)].0],
                        &asset.skins,
                        source,
                    )
                },
            )
        })
        .transpose()?;
    let scalp = if groom_attached {
        let mut scalp_draws = parts
            .iter()
            .enumerate()
            .filter(|(_, part)| part.authored_scalp);
        let (draw, _) = scalp_draws
            .next()
            .ok_or("Authored groom needs a LOD0 head primitive")?;
        if scalp_draws.next().is_some() {
            return Err("Authored groom has multiple LOD0 head primitives".into());
        }
        Some(Scalp {
            draw,
            center,
            height,
        })
    } else {
        None
    };
    if super::eyes::procedural_eyes_enabled() {
        wet_lid_margins(&mut parts);
    }
    let draw_sources = parts.iter().map(|part| part.source).collect();
    let cloth_draws = parts
        .iter()
        .enumerate()
        .filter(|(_, part)| part.cloth)
        .map(|(index, _)| index)
        .collect();
    let eye_edge_draws = parts
        .iter()
        .enumerate()
        .filter(|(_, part)| part.eye_edge)
        .map(|(index, _)| index)
        .collect();
    let mut animated = Vec::new();
    let draws = parts
        .into_iter()
        .map(|mut part| {
            for vertex in &mut part.draw.item.vertices {
                vertex.position =
                    normalize_position(Vec3::from_array(vertex.position), center, height, waist);
            }
            if waist != 0.0 {
                recompute_normals(&mut part.draw.item);
            }
            animated.push(part.animated);
            part.draw
        })
        .collect();
    let pose = match selected_clip {
        Some(clip) => Some(PlaybackPose::Clip(clip)),
        None if secondary_motion.is_some() || animated.iter().any(Option::is_some) => {
            let mut palettes = vec![Vec::new(); asset.skins.len()];
            for part in animated.iter().flatten() {
                if let Some((index, _)) = &part.skin
                    && palettes[*index].is_empty()
                {
                    palettes[*index] = skin_palette(&asset.skins[*index], &world)?;
                }
            }
            Some(PlaybackPose::Rest(SampledPose { world, palettes }))
        }
        None => None,
    };
    let playback = pose.map(|pose| Playback {
        pose,
        parts: animated,
        center,
        height,
        baseline_waist: waist,
        secondary_motion,
    });
    Ok(Staged {
        draws,
        draw_sources,
        cloth_draws,
        eye_edge_draws,
        playback,
        source_skins: asset.skins.len(),
        source_clips: asset.animations.len(),
        take_morphs,
        scalp,
        body_control_summary,
        body_control_rest_positions: body_control
            .as_ref()
            .map(|body| body.evaluation.vertices.clone()),
    })
}

pub(super) fn normalize_position(
    position: Vec3,
    center: Vec3,
    height: f32,
    waist: f32,
) -> [f32; 3] {
    let [x, y, z] = ((position - center) / height).to_array();
    let across = (1.0 - (x.abs() - 0.11).max(0.0) / 0.06).clamp(0.0, 1.0);
    let band = (1.0 - ((y - 0.06) / 0.15).abs()).clamp(0.0, 1.0);
    let blend = across * band * band * (3.0 - 2.0 * band);
    [
        x * (1.0 + 0.25 * waist * blend),
        y,
        z * (1.0 + 0.19 * waist * blend),
    ]
}

fn world_normal(normal: [f32; 3], matrix: Mat4) -> Vec3 {
    matrix
        .inverse()
        .transpose()
        .transform_vector3(Vec3::from_array(normal))
        .normalize_or(Vec3::Y)
}

fn recompute_normals(item: &mut HardwareDrawItem3D) {
    let positions = item
        .vertices
        .iter()
        .map(|vertex| Vec3::from_array(vertex.position))
        .collect::<Vec<_>>();
    let normals = foreplay_persona::face_library::mesh_normals(&positions, &item.indices);
    for (vertex, normal) in item.vertices.iter_mut().zip(normals) {
        vertex.normal = normal.to_array();
    }
}
fn skin_palette(skin: &GlbSkin, world: &[Mat4]) -> Result<Vec<Mat4>, String> {
    let inverse = skin.inverse_bind_mat4s();
    skin.joints
        .iter()
        .enumerate()
        .map(|(index, &joint)| {
            Ok(*world
                .get(joint)
                .ok_or("skin joint is outside the Persona source hierarchy")?
                * *inverse.get(index).ok_or("missing inverse bind matrix")?)
        })
        .collect()
}

/// Convert a parsed primitive's skin attributes into normalized per-vertex
/// influence lists aligned with its POSITION order.
pub(super) fn normalized_skin_pairs(
    primitive: &foreplay_assets::glb::GlbPrimitive,
) -> Vec<Vec<(usize, f32)>> {
    primitive
        .joints_0
        .iter()
        .zip(&primitive.weights_0)
        .map(|(joints, weights)| {
            let mut pairs: Vec<(usize, f32)> = joints
                .iter()
                .zip(weights)
                .filter(|(_, weight)| **weight > 0.0 && weight.is_finite())
                .map(|(&joint, &weight)| (joint as usize, weight))
                .collect();
            let total: f32 = pairs.iter().map(|(_, weight)| *weight).sum();
            if total > 0.0 {
                for (_, weight) in &mut pairs {
                    *weight /= total;
                }
            }
            pairs
        })
        .collect()
}

#[derive(Debug)]
struct SkinWeights(Vec<Vec<(usize, f32)>>);

impl SkinWeights {
    fn transforms(&self, palette: &[Mat4], mesh_world: Mat4) -> Vec<Mat4> {
        self.0
            .iter()
            .map(|weights| {
                if weights.is_empty() {
                    return mesh_world;
                }
                weights.iter().fold(Mat4::ZERO, |matrix, &(joint, weight)| {
                    matrix + palette[joint] * weight
                })
            })
            .collect()
    }
}

fn skin_weights(
    primitive: &gltf::Primitive<'_>,
    bin: &[u8],
    joint_count: usize,
    count: usize,
) -> Result<SkinWeights, String> {
    let reader = primitive.reader(|buffer| (buffer.index() == 0).then_some(bin));
    let mut influences = vec![Vec::new(); count];
    for (semantic, _) in primitive.attributes() {
        let gltf::Semantic::Joints(set) = semantic else {
            continue;
        };
        let joints = reader
            .read_joints(set)
            .ok_or("missing joint indices")?
            .into_u16();
        let weights = reader
            .read_weights(set)
            .ok_or("missing skin weights")?
            .into_f32();
        if joints.len() != count || weights.len() != count {
            return Err("invalid skin attribute length".into());
        }
        for (influences, (joints, weights)) in influences.iter_mut().zip(joints.zip(weights)) {
            for (joint, weight) in joints.into_iter().zip(weights) {
                if !weight.is_finite() || weight < 0.0 {
                    return Err("invalid skin weight".into());
                }
                if weight > 0.0 {
                    let joint = usize::from(joint);
                    if joint >= joint_count {
                        return Err("invalid skin joint index".into());
                    }
                    influences.push((joint, weight));
                }
            }
        }
    }
    for weights in &mut influences {
        let total = weights.iter().map(|(_, weight)| weight).sum::<f32>();
        if !total.is_finite() {
            return Err("skin weights overflow".into());
        }
        for (_, weight) in weights {
            *weight /= total;
        }
    }
    Ok(SkinWeights(influences))
}

/// `FOREPLAY_PERSONA_SKIN_SSS` (0..1, default 1) scales skin scattering.
fn skin_sss_strength() -> f32 {
    std::env::var("FOREPLAY_PERSONA_SKIN_SSS")
        .ok()
        .and_then(|value| value.parse::<f32>().ok())
        .unwrap_or(1.0)
        .clamp(0.0, 1.0)
}

fn material_maps(
    material: gltf::Material<'_>,
    document: &gltf::Document,
    bin: &[u8],
) -> MaterialMaps {
    let pbr = material.pbr_metallic_roughness();
    let albedo = pbr
        .base_color_texture()
        .filter(|map| map.tex_coord() == 0)
        .and_then(|map| texture(map.texture(), bin));
    let normal = material
        .normal_texture()
        .filter(|map| map.tex_coord() == 0)
        .and_then(|map| {
            let mut image = texture(map.texture(), bin)?;
            for pixel in image.pixels_mut() {
                for channel in &mut pixel.0[..2] {
                    *channel = (127.5 + (f32::from(*channel) - 127.5) * map.scale()).round() as u8;
                }
            }
            Some(image)
        });
    let roughness = pbr
        .metallic_roughness_texture()
        .filter(|map| map.tex_coord() == 0)
        .and_then(|map| texture(map.texture(), bin));
    let mask = if material.alpha_mode() == gltf::material::AlphaMode::Mask {
        albedo.as_ref().map(|image| {
            (
                image.width(),
                image.height(),
                image.pixels().map(|pixel| pixel[3]).collect(),
            )
        })
    } else {
        None
    };
    let alpha_blend = material.alpha_mode() == gltf::material::AlphaMode::Blend;
    let pbr =
        (albedo.is_some() || normal.is_some() || roughness.is_some() || alpha_blend).then(|| {
            let image = |image: image::RgbaImage| {
                ImportedImage::new(image.width(), image.height(), image.into_raw())
            };
            let textures = ImportedPbrTextures {
                albedo: albedo.and_then(image),
                normal: normal.and_then(image),
                roughness: roughness
                    .and_then(image)
                    .map(ImportedImage::with_packed_metallic_roughness),
                ..Default::default()
            };
            if !alpha_blend {
                return Arc::new(textures);
            }
            let mut textures = textures.with_alpha_blend(material.double_sided());
            if let Some((strength, rotation, direction)) =
                read_blended_anisotropy(&material, document, bin)
            {
                textures = textures.with_blended_anisotropy(strength, rotation, direction);
            }
            Arc::new(textures)
        });
    MaterialMaps { pbr, mask }
}

fn read_blended_anisotropy(
    material: &gltf::Material<'_>,
    document: &gltf::Document,
    bin: &[u8],
) -> Option<(f32, f32, Option<ImportedImage>)> {
    let ext = material.extension_value("KHR_materials_anisotropy")?;
    let strength = ext.get("anisotropyStrength")?.as_f64()? as f32;
    if !strength.is_finite() || strength <= 0.0 {
        return None;
    }
    let rotation = ext
        .get("anisotropyRotation")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0) as f32;
    let direction = match ext.get("anisotropyTexture") {
        Some(source) => {
            if source
                .get("texCoord")
                .is_some_and(|coord| coord.as_u64() != Some(0))
                || source
                    .pointer("/extensions/KHR_texture_transform")
                    .is_some()
            {
                return None;
            }
            let index = usize::try_from(source.get("index")?.as_u64()?).ok()?;
            let direction = document.textures().nth(index)?;
            let sampler = direction.sampler();
            let image = texture(direction, bin)?;
            Some(
                ImportedImage::new(image.width(), image.height(), image.into_raw())?
                    .with_uv_sampler(direction_sampler(sampler)),
            )
        }
        None => None,
    };
    Some((strength, rotation, direction))
}

fn direction_sampler(sampler: gltf::texture::Sampler<'_>) -> wgpu::SamplerDescriptor<'static> {
    use gltf::texture::{MagFilter, MinFilter, WrappingMode};
    let address = |mode| match mode {
        WrappingMode::ClampToEdge => wgpu::AddressMode::ClampToEdge,
        WrappingMode::MirroredRepeat => wgpu::AddressMode::MirrorRepeat,
        WrappingMode::Repeat => wgpu::AddressMode::Repeat,
    };
    wgpu::SamplerDescriptor {
        label: Some("imported_anisotropy_sampler"),
        address_mode_u: address(sampler.wrap_s()),
        address_mode_v: address(sampler.wrap_t()),
        mag_filter: match sampler.mag_filter() {
            Some(MagFilter::Nearest) => wgpu::FilterMode::Nearest,
            _ => wgpu::FilterMode::Linear,
        },
        min_filter: match sampler.min_filter() {
            Some(
                MinFilter::Nearest
                | MinFilter::NearestMipmapNearest
                | MinFilter::NearestMipmapLinear,
            ) => wgpu::FilterMode::Nearest,
            _ => wgpu::FilterMode::Linear,
        },
        ..Default::default()
    }
}

fn texture(texture: gltf::Texture<'_>, bin: &[u8]) -> Option<image::RgbaImage> {
    let gltf::image::Source::View { view, .. } = texture.source().source() else {
        return None;
    };
    let bytes = bin.get(view.offset()..view.offset().checked_add(view.length())?)?;
    let mut reader = image::ImageReader::new(io::Cursor::new(bytes))
        .with_guessed_format()
        .ok()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(96 * 1024 * 1024);
    reader.limits(limits);
    Some(reader.decode().ok()?.to_rgba8())
}

#[cfg(test)]
mod mouth_tests {
    use super::*;

    /// Two lip rows touching along x from -2 to 2 cm; the lower one drops
    /// when the jaw opens.
    fn lips() -> (Vec<Vec3>, Vec<[f32; 3]>) {
        let mut positions = Vec::new();
        let mut jaw = Vec::new();
        for i in -30_i32..=30 {
            let x = i as f32 * 0.001;
            for (y, open) in [(0.0001, 0.0), (-0.0001, if i.abs() <= 20 { -0.025 } else { 0.0 })] {
                positions.push(Vec3::new(x, y, 0.0));
                jaw.push([0.0, open, 0.0]);
            }
        }
        (positions, jaw)
    }

    #[test]
    fn mouth_corners_are_where_the_lips_stop_parting() {
        let (positions, jaw) = lips();
        let corners = find_mouth_corners(&positions, &jaw);
        assert_eq!(corners.len(), 2);
        assert!((corners[0].x + 0.020).abs() < 0.0011, "{corners:?}");
        assert!((corners[1].x - 0.020).abs() < 0.0011, "{corners:?}");
        assert!(find_mouth_corners(&positions, &vec![[0.0; 3]; positions.len()]).is_empty());
    }

    #[test]
    fn softening_flattens_the_corner_and_leaves_the_lips() {
        let (positions, jaw) = lips();
        let corners = find_mouth_corners(&positions, &jaw);
        let bumpy = |i: usize| Vec3::new(if i % 4 < 2 { 0.5 } else { -0.5 }, 0.0, 1.0).normalize();
        let mut normals: Vec<[f32; 3]> =
            (0..positions.len()).map(|i| bumpy(i).to_array()).collect();
        let before = normals.clone();
        soften_normals(&positions, &mut normals, &corners);
        for (i, point) in positions.iter().enumerate() {
            if point.x.abs() < 0.015 {
                let change = Vec3::from_array(normals[i]) - Vec3::from_array(before[i]);
                assert!(change.length() < 1e-5);
            } else if (point.x.abs() - 0.022).abs() < 0.001 {
                assert!(normals[i][0].abs() < before[i][0].abs() * 0.5);
            }
        }
    }
}
