// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Real-asset acceptance tests for `CharacterDocument.body_controls` on the
//! portable Player path. They skip gracefully when the Apache-2.0 MHR v1.2.2
//! Full Body Starter GLB is not present locally.

use super::tests::triangle_source;
use super::*;
use foreplay_persona::body_controls::{BodyControlId, BodyControlState};
use foreplay_persona::body_controls_base::{BodyControlBaseMesh, locate_local_mhr_starter};
use std::fs;
use super_persona::{CharacterSourceOrigin, CharacterSourceProvenance};

#[derive(Debug, PartialEq)]
struct DrawSnapshot {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

fn snapshot(draws: &[PersonaDraw]) -> Vec<DrawSnapshot> {
    draws
        .iter()
        .map(|draw| DrawSnapshot {
            positions: draw.item.vertices.iter().map(|v| v.position).collect(),
            normals: draw.item.vertices.iter().map(|v| v.normal).collect(),
            uvs: draw.item.vertices.iter().map(|v| v.uv).collect(),
            indices: draw.item.indices.clone(),
        })
        .collect()
}

fn temp_fixture_dir(tag: &str) -> std::path::PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "persona-body-controls-{tag}-{}-{}-{}",
        std::process::id(),
        NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn provenance() -> CharacterSourceProvenance {
    CharacterSourceProvenance {
        origin: CharacterSourceOrigin::Local,
        label: "MHR starter body-controls fixture".into(),
    }
}

fn body_control_scene(id: NodeId, revision: i64, clip: Option<&str>) -> IrScene {
    let mut actor = crate::runtime::create_ir_node(id, "Hero", "MeshInstance3D");
    actor.properties.insert(
        "persona_document".into(),
        IrValue::String("Hero.persona.json".into()),
    );
    actor
        .properties
        .insert("persona_document_revision".into(), IrValue::I64(revision));
    if let Some(clip) = clip {
        actor
            .properties
            .insert("persona_clip".into(), IrValue::String(clip.into()));
        actor
            .properties
            .insert("persona_clip_loop".into(), IrValue::Bool(false));
    }
    let mut scene = IrScene::new("Portable body controls");
    scene.nodes.insert(id, actor);
    scene
}

struct Read {
    draws: Vec<DrawSnapshot>,
    body_controls: Option<BodyControlState>,
    summary: Option<PersonaBodyControlSummary>,
    clip: Option<String>,
}

fn read_revision(
    scene_path: &Path,
    id: NodeId,
    revision: i64,
    clip: Option<&str>,
    elapsed: f64,
) -> Read {
    let scene = body_control_scene(id, revision, clip);
    let staged = PortablePersonaScene::load(scene_path, &scene).unwrap();
    let node = &scene.nodes[&id];
    let draws: Vec<PersonaDraw> = staged.draws(node, elapsed).unwrap().collect();
    let instance = &staged.instances()[&id];
    Read {
        draws: snapshot(&draws),
        body_controls: instance.body_controls.clone(),
        summary: instance.body_control_summary,
        clip: instance.selected_clip().map(str::to_owned),
    }
}

fn local_mhr_starter_shorts_or_skip(what: &str) -> Option<std::path::PathBuf> {
    if let Some(path) = std::env::var_os("FOREPLAY_PERSONA_MHR_STARTER_SHORTS")
        .map(std::path::PathBuf::from)
        .filter(|path| path.is_file())
    {
        return Some(path);
    }
    if let Some(starter) = locate_local_mhr_starter() {
        if let Some(candidate) = starter
            .parent()
            .map(|dir| dir.join("MHR Full Body Starter - Studio Shorts.glb"))
            .filter(|path| path.is_file())
        {
            return Some(candidate);
        }
    }
    eprintln!(
        "skipping {what}: set FOREPLAY_PERSONA_MHR_STARTER_SHORTS or place \
         'MHR Full Body Starter - Studio Shorts.glb' beside the starter"
    );
    None
}

fn local_mhr_starter_or_skip(what: &str) -> Option<std::path::PathBuf> {
    match locate_local_mhr_starter() {
        Some(path) => Some(path),
        None => {
            eprintln!(
                "skipping {what}: set FOREPLAY_PERSONA_MHR_STARTER or check out \
                 persona/Persona-Native-Starter/MHR Full Body Starter.glb"
            );
            None
        }
    }
}

#[test]
fn real_mhr_starter_body_controls_change_portable_player_rest_positions() {
    let Some(starter) = local_mhr_starter_or_skip("real MHR starter body-controls Player test")
    else {
        return;
    };
    let root = temp_fixture_dir("real");
    let glb_path = root.join("Hero.glb");
    fs::copy(&starter, &glb_path).unwrap();
    let document_path = root.join("Hero.persona.json");
    CharacterDocument::create(&document_path, &glb_path, provenance()).unwrap();

    // Revision 0 has no `body_controls` (legacy document shape). Revising it
    // to an all-neutral state attaches the field without changing geometry,
    // and the next revision attaches a non-default control.
    let neutral = BodyControlState::default();
    let revised =
        CharacterDocument::publish_body_controls(&document_path, 0, neutral.clone()).unwrap();
    assert_eq!(revised.revision(), 1);
    assert_eq!(revised.body_controls(), Some(&neutral));
    let mut muscle = BodyControlState::default();
    muscle.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
    let revised =
        CharacterDocument::publish_body_controls(&document_path, 1, muscle.clone()).unwrap();
    assert_eq!(revised.revision(), 2);
    assert_eq!(revised.body_controls(), Some(&muscle));
    let reopened = CharacterDocument::open(&document_path).unwrap();
    assert_eq!(reopened.revision(), 2);
    assert_eq!(reopened.body_controls(), Some(&muscle));

    let scene_path = root.join("Cast.fscn");
    let id = NodeId::new(1, 1).unwrap();

    // Revision 0: no body state at all (existing behavior).
    let absent = read_revision(&scene_path, id, 0, None, 0.0);
    assert!(absent.body_controls.is_none());
    assert!(absent.summary.is_none());
    // Revision 1: attached, all-neutral state must be byte-identical.
    let attached_neutral = read_revision(&scene_path, id, 1, None, 0.0);
    assert_eq!(attached_neutral.body_controls.as_ref(), Some(&neutral));
    assert_eq!(
        attached_neutral.summary,
        Some(PersonaBodyControlSummary {
            moved_vertices: 0,
            max_displacement_m: 0.0,
        })
    );
    assert_eq!(
        attached_neutral.draws, absent.draws,
        "attaching an all-neutral body_controls state must keep geometry and normals identical"
    );
    assert_eq!(absent.draws.len(), 1);
    assert_eq!(absent.draws[0].positions.len(), 19_455);
    assert_eq!(absent.draws[0].indices.len(), 110_622);

    // Revision 2: the non-default state reaches the actual draw vertices.
    let deformed = read_revision(&scene_path, id, 2, None, 0.0);
    assert_eq!(deformed.body_controls.as_ref(), Some(&muscle));
    let summary = deformed.summary.unwrap();
    assert_eq!(summary.moved_vertices, 19_455);
    assert!(
        (summary.max_displacement_m * 1000.0 - 26.885).abs() < 0.05,
        "expected the 26.885 mm preview displacement, got {} mm",
        summary.max_displacement_m * 1000.0
    );
    assert_eq!(deformed.draws.len(), 1);
    assert_eq!(deformed.draws[0].indices, absent.draws[0].indices);
    assert_eq!(deformed.draws[0].uvs, absent.draws[0].uvs);

    let base = BodyControlBaseMesh::load(&glb_path).unwrap();
    let evaluation = base.evaluate(&muscle).unwrap();
    assert_eq!(evaluation.moved_vertices, 19_455);
    assert!((evaluation.max_displacement_m * 1000.0 - 26.885).abs() < 0.05);

    let mut moved_on_player = 0usize;
    let mut max_delta = 0.0_f32;
    for (index, ((before, after), (rest, evaluated))) in absent.draws[0]
        .positions
        .iter()
        .zip(&deformed.draws[0].positions)
        .zip(base.rest_vertices().iter().zip(&evaluation.vertices))
        .enumerate()
    {
        let delta = Vec3::from_array(*after) - Vec3::from_array(*before);
        max_delta = max_delta.max(delta.length());
        let preview_delta = rest.distance(*evaluated);
        if preview_delta > 1e-3 {
            assert!(
                delta.length() > 0.0,
                "vertex {index} moved {preview_delta} m in the base evaluation but not in the Player draw"
            );
            moved_on_player += 1;
        }
        if preview_delta == 0.0 {
            assert_eq!(
                delta,
                Vec3::ZERO,
                "vertex {index} did not move in the base evaluation"
            );
        }
    }
    assert!(
        moved_on_player > 10_000,
        "expected the muscle control to reach the rendered mesh, got {moved_on_player} moved vertices"
    );
    assert!(
        max_delta > 0.01,
        "the normalized Player draw should carry the body displacement, got {max_delta}"
    );

    // Existing named-point morph controls (`persona_live_controls`) still apply
    // on top of the body-controlled rest positions.
    let mut morphed_scene = body_control_scene(id, 2, None);
    morphed_scene.nodes.get_mut(&id).unwrap().properties.insert(
        "persona_live_controls".into(),
        IrValue::Map(BTreeMap::from([(
            "face/blink_left".into(),
            IrValue::F64(1.0),
        )])),
    );
    let morphed = PortablePersonaScene::load(&scene_path, &morphed_scene).unwrap();
    let morphed: Vec<PersonaDraw> = morphed
        .draws(&morphed_scene.nodes[&id], 0.0)
        .unwrap()
        .collect();
    assert_ne!(
        snapshot(&morphed)[0].positions,
        deformed.draws[0].positions,
        "named morph controls must still apply on top of the body-controlled base"
    );

    // Existing clip playback still composes with the evaluated rest positions.
    let clipped_neutral = read_revision(&scene_path, id, 1, Some("Forearm flex"), 0.0);
    let clipped_deformed = read_revision(&scene_path, id, 2, Some("Forearm flex"), 0.0);
    assert_eq!(clipped_neutral.clip.as_deref(), Some("Forearm flex"));
    assert_eq!(clipped_deformed.clip.as_deref(), Some("Forearm flex"));
    assert_ne!(
        clipped_deformed.draws[0].positions, clipped_neutral.draws[0].positions,
        "a clip must still deform the body-controlled rest positions"
    );

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn real_mhr_starter_body_controls_preserve_controls_revisions_and_save_load() {
    let Some(starter) = local_mhr_starter_or_skip("real MHR starter body-controls revision test")
    else {
        return;
    };
    let root = temp_fixture_dir("revisions");
    let glb_path = root.join("Hero.glb");
    fs::copy(&starter, &glb_path).unwrap();
    let document_path = root.join("Hero.persona.json");
    let document = CharacterDocument::create(&document_path, &glb_path, provenance()).unwrap();
    assert!(document.body_controls().is_none());

    // An in-memory revision bump mirrors the disk publish without changing files.
    let mut state = BodyControlState::default();
    state.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
    let in_memory = document.with_revised_body_controls(state.clone()).unwrap();
    assert_eq!(in_memory.revision(), 1);
    assert_eq!(in_memory.body_controls(), Some(&state));
    assert!(
        CharacterDocument::open(&document_path)
            .unwrap()
            .body_controls()
            .is_none()
    );

    // Publish the same state to disk, then add an unrelated control map value.
    let published =
        CharacterDocument::publish_body_controls(&document_path, 0, state.clone()).unwrap();
    assert_eq!(published.revision(), 1);
    let controls = BTreeMap::from([("face/blink_left".to_string(), 1.0_f32)]);
    let with_controls =
        CharacterDocument::publish_controls(&document_path, 1, controls.clone()).unwrap();
    assert_eq!(with_controls.revision(), 2);
    assert_eq!(with_controls.controls(), &controls);
    assert_eq!(with_controls.body_controls(), Some(&state));

    let reopened = CharacterDocument::open(&document_path).unwrap();
    assert_eq!(reopened.revision(), 2);
    assert_eq!(reopened.body_controls(), Some(&state));
    assert_eq!(reopened.controls(), &controls);

    // A pinned scene revision still loads and evaluates its own body state.
    let scene_path = root.join("Cast.fscn");
    let id = NodeId::new(1, 1).unwrap();
    let pinned = read_revision(&scene_path, id, 1, None, 0.0);
    assert_eq!(pinned.body_controls.as_ref(), Some(&state));
    let summary = pinned.summary.unwrap();
    assert_eq!(summary.moved_vertices, 19_455);
    assert!((summary.max_displacement_m * 1000.0 - 26.885).abs() < 0.05);
    let latest = read_revision(&scene_path, id, 2, None, 0.0);
    assert_eq!(latest.body_controls.as_ref(), Some(&state));
    assert_eq!(
        latest.summary, pinned.summary,
        "publishing named controls must keep the attached body-control evaluation"
    );
    assert_ne!(
        latest.draws, pinned.draws,
        "the published named morph control must still apply on top of the body-controlled base"
    );
    assert!(
        PortablePersonaScene::load(&scene_path, &body_control_scene(id, 99, None))
            .unwrap_err()
            .contains("current revision is 2")
    );

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn body_controls_on_a_non_starter_source_fail_closed_instead_of_being_ignored() {
    let root = temp_fixture_dir("non-starter");
    let glb_path = root.join("Hero.glb");
    let document_path = root.join("Hero.persona.json");
    fs::write(&glb_path, triangle_source()).unwrap();
    CharacterDocument::create(&document_path, &glb_path, provenance()).unwrap();
    let mut state = BodyControlState::default();
    state.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
    CharacterDocument::publish_body_controls(&document_path, 0, state).unwrap();

    let scene_path = root.join("Cast.fscn");
    let id = NodeId::new(1, 1).unwrap();
    let error = PortablePersonaScene::load(&scene_path, &body_control_scene(id, 1, None))
        .err()
        .expect("a non-MHR source with attached body controls must not silently ignore them");
    assert!(error.contains("body_controls"), "{error}");
    assert!(error.contains("MHR Full Body Starter"), "{error}");

    // With no attached body state the same source still loads exactly as before.
    let absent = PortablePersonaScene::load(&scene_path, &body_control_scene(id, 0, None)).unwrap();
    assert!(absent.instances()[&id].body_controls.is_none());

    fs::remove_dir_all(root).unwrap();
}

#[test]
fn real_studio_shorts_multi_mesh_body_controls_apply_to_the_canonical_body_plus_garments() {
    let Some(shorts) =
        local_mhr_starter_shorts_or_skip("real Studio Shorts multi-mesh body-controls test")
    else {
        return;
    };
    let root = temp_fixture_dir("shorts");
    let glb_path = root.join("Hero.glb");
    fs::copy(&shorts, &glb_path).unwrap();
    let document_path = root.join("Hero.persona.json");
    CharacterDocument::create(&document_path, &glb_path, provenance()).unwrap();
    let neutral = BodyControlState::default();
    CharacterDocument::publish_body_controls(&document_path, 0, neutral.clone()).unwrap();
    let mut muscle = BodyControlState::default();
    muscle.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
    CharacterDocument::publish_body_controls(&document_path, 1, muscle.clone()).unwrap();

    let scene_path = root.join("Cast.fscn");
    let id = NodeId::new(1, 1).unwrap();

    // Revision 0: multi-mesh document without body_controls loads and renders
    // the body plus three shorts primitives unchanged.
    let absent = read_revision(&scene_path, id, 0, None, 0.0);
    assert!(absent.body_controls.is_none());
    assert_eq!(absent.draws.len(), 4, "body + three shorts primitives");
    assert!(
        absent
            .draws
            .iter()
            .any(|draw| draw.positions.len() == 19_455),
        "the canonical body primitive is rendered"
    );
    assert_eq!(
        absent
            .draws
            .iter()
            .filter(|draw| draw.positions.len() == 1_526)
            .count(),
        3,
        "the three shorts primitives are rendered"
    );

    // Revision 1: attached all-neutral state keeps the multi-mesh draw list
    // byte-identical (absent behavior is unchanged).
    let attached_neutral = read_revision(&scene_path, id, 1, None, 0.0);
    assert_eq!(attached_neutral.body_controls.as_ref(), Some(&neutral));
    assert_eq!(attached_neutral.draws, absent.draws);

    // Revision 2: body controls load instead of failing on the multi-mesh GLB.
    let deformed = read_revision(&scene_path, id, 2, None, 0.0);
    assert_eq!(deformed.body_controls.as_ref(), Some(&muscle));
    let summary = deformed.summary.unwrap();
    assert_eq!(summary.moved_vertices, 19_455);
    assert!((summary.max_displacement_m * 1000.0 - 26.885).abs() < 0.05);
    assert_eq!(deformed.draws.len(), 4);

    let body_draw = deformed
        .draws
        .iter()
        .position(|draw| draw.positions.len() == 19_455)
        .expect("the canonical body primitive is still rendered");
    let mut moved_body = 0usize;
    let mut moved_garments = 0usize;
    for (index, (before, after)) in absent.draws.iter().zip(&deformed.draws).enumerate() {
        assert_eq!(before.indices, after.indices);
        assert_eq!(before.uvs, after.uvs);
        let moved = before
            .positions
            .iter()
            .zip(&after.positions)
            .filter(|(before, after)| Vec3::from_array(**before) != Vec3::from_array(**after))
            .count();
        if index == body_draw {
            moved_body = moved;
        } else {
            moved_garments += moved;
        }
    }
    assert!(
        moved_body > 10_000,
        "body controls must move the canonical body inside the multi-mesh GLB, got {moved_body}"
    );
    assert_eq!(
        moved_garments, 4_578,
        "all 4,578 shorts vertices across the three primitives should receive the approximate displacement"
    );
    assert_eq!(
        deformed.draws[body_draw].positions.len(),
        19_455,
        "the body primitive keeps its vertex count"
    );

    // Existing clip playback still composes with the multi-mesh body path.
    let clipped = read_revision(&scene_path, id, 2, Some("Forearm flex"), 0.0);
    assert_eq!(clipped.clip.as_deref(), Some("Forearm flex"));
    assert_eq!(clipped.draws.len(), 4);
    assert!(
        clipped.draws[body_draw].positions != absent.draws[body_draw].positions,
        "a clip must still deform the body-controlled body inside a multi-mesh GLB"
    );

    fs::remove_dir_all(root).unwrap();
}

// ---- garment contact measurement (round 10) ----

use foreplay_physics::TriMeshCollider3D;

struct ContactStats {
    inside: usize,
    below_half_mm: usize,
    min_clearance_m: f32,
    median_clearance_m: f32,
}

/// Surface contact of garment vertices against the closed body triangle mesh.
///
/// `inside` uses ray-parity against the body mesh. `clearances` use the
/// nearest body surface distance (`TriMeshCollider3D::collide_sphere`) with
/// its sign from the parity test. Distances are in the same metres as the
/// evaluated rest-pose vertices.
fn measure_contact(body: &[Vec3], body_indices: &[u32], garment: &[Vec3]) -> ContactStats {
    let triangles: Vec<[u32; 3]> = body_indices
        .chunks_exact(3)
        .map(|tri| [tri[0], tri[1], tri[2]])
        .collect();
    let collider = TriMeshCollider3D::new(body, &triangles);
    let ray_dir = Vec3::new(0.243, 0.521, 0.819).normalize();
    let radius = 0.2_f32;
    let mut inside = 0usize;
    let mut clearances = Vec::with_capacity(garment.len());
    for &point in garment {
        let manifold = collider
            .collide_sphere(point, radius)
            .expect("the body surface surrounds the garment");
        let distance = radius - manifold.penetration;
        let mut hits = 0usize;
        let mut origin = point;
        let mut remaining = 8.0_f32;
        for _ in 0..128 {
            let Some(hit) = collider.ray_cast(origin, ray_dir, remaining) else {
                break;
            };
            hits += 1;
            let advance = hit.distance + 1e-5;
            if advance >= remaining {
                break;
            }
            remaining -= advance;
            origin += ray_dir * advance;
        }
        let is_inside = hits % 2 == 1;
        if is_inside {
            inside += 1;
        }
        clearances.push(if is_inside { -distance } else { distance });
    }
    clearances.sort_by(f32::total_cmp);
    let below_half_mm = clearances.iter().filter(|&&d| d < -0.0005).count();
    ContactStats {
        inside,
        below_half_mm,
        min_clearance_m: *clearances.first().unwrap_or(&0.0),
        median_clearance_m: clearances[clearances.len() / 2],
    }
}

/// Counts garment triangle edges that pierce the closed body surface. This is
/// an edge-crossing proxy for cloth/body triangle intersections that the
/// nearest-vertex clearance test can miss.
fn count_garment_edge_crossings(
    body: &[Vec3],
    body_indices: &[u32],
    garment: &[Vec3],
    garment_primitives: &[&foreplay_assets::glb::GlbPrimitive],
) -> usize {
    let body_triangles: Vec<[u32; 3]> = body_indices
        .chunks_exact(3)
        .map(|tri| [tri[0], tri[1], tri[2]])
        .collect();
    let collider = TriMeshCollider3D::new(body, &body_triangles);
    let mut crossings = 0usize;
    for primitive in garment_primitives {
        let indices = primitive.indices.as_deref().unwrap_or(&[]);
        for tri in indices.chunks_exact(3) {
            let pts = [
                garment[tri[0] as usize],
                garment[tri[1] as usize],
                garment[tri[2] as usize],
            ];
            for e in 0..3 {
                let a = pts[e];
                let b = pts[(e + 1) % 3];
                let d = b - a;
                let len = d.length();
                if len < 1e-7 {
                    continue;
                }
                let dir = d / len;
                let margin = (len * 0.01).min(1e-4);
                if len > 2.0 * margin
                    && collider
                        .ray_cast(a + dir * margin, dir, len - 2.0 * margin)
                        .is_some()
                {
                    crossings += 1;
                }
            }
        }
    }
    crossings
}

struct StudioShortsGeometry {
    base: BodyControlBaseMesh,
    asset: foreplay_assets::glb::LoadedGlbAsset,
    rest: Vec<Vec3>,
}

fn studio_shorts_geometry(bytes: &[u8]) -> StudioShortsGeometry {
    let located = BodyControlBaseMesh::find_documented_mhr_starter(bytes)
        .unwrap()
        .expect("Studio Shorts contains the canonical body primitive");
    let asset = foreplay_assets::glb::load_glb_or_gltf_bytes(bytes).unwrap();
    let rest = asset.meshes[1].primitives[0]
        .positions
        .iter()
        .map(|&position| Vec3::from_array(position))
        .collect();
    StudioShortsGeometry {
        base: located.base,
        asset,
        rest,
    }
}

fn garment_primitives(geometry: &StudioShortsGeometry) -> Vec<&foreplay_assets::glb::GlbPrimitive> {
    geometry.asset.meshes[1].primitives.iter().collect()
}

fn measure_motion(fitted: &[Vec3], rest: &[Vec3]) -> f32 {
    fitted
        .iter()
        .zip(rest)
        .map(|(after, before)| after.distance(*before))
        .fold(0.0_f32, f32::max)
}

fn studio_shorts_states() -> [(&'static str, BodyControlState); 3] {
    let mut muscle = BodyControlState::default();
    muscle.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
    let mut height = BodyControlState::default();
    height.set(BodyControlId::ProportionHeight, 5.0).unwrap();
    [
        ("neutral", BodyControlState::default()),
        ("muscle=1.0", muscle),
        ("height=+5cm", height),
    ]
}

#[test]
fn real_studio_shorts_body_control_contact_clears_across_controls() {
    let Some(shorts_path) = local_mhr_starter_shorts_or_skip("Studio Shorts contact test") else {
        return;
    };
    let bytes = fs::read(&shorts_path).unwrap();
    let geometry = studio_shorts_geometry(&bytes);
    let prims = garment_primitives(&geometry);
    for (label, state) in studio_shorts_states() {
        let (evaluation, fitted) =
            foreplay_persona::body_controls::evaluate_body_controls_with_attachment(
                geometry.base.body_control_base(),
                &state,
                &geometry.rest,
            )
            .unwrap();
        if label == "neutral" {
            assert_eq!(evaluation.vertices, geometry.base.rest_vertices());
            assert_eq!(fitted, geometry.rest);
        }
        let contact = measure_contact(&evaluation.vertices, geometry.base.indices(), &fitted);
        let crossings = count_garment_edge_crossings(
            &evaluation.vertices,
            geometry.base.indices(),
            &fitted,
            &prims,
        );
        let motion = measure_motion(&fitted, &geometry.rest);
        eprintln!(
            "studio shorts {label}: inside={} below_0.5mm={} min={:.3}mm median={:.3}mm crossings={} max_move={:.3}mm",
            contact.inside,
            contact.below_half_mm,
            contact.min_clearance_m * 1000.0,
            contact.median_clearance_m * 1000.0,
            crossings,
            motion * 1000.0
        );
        assert_eq!(
            contact.inside, 0,
            "{label}: garment vertices inside the body"
        );
        assert_eq!(
            contact.below_half_mm, 0,
            "{label}: garment vertices below the body surface"
        );
        assert_eq!(
            crossings, 0,
            "{label}: garment edges piercing the body surface"
        );
        assert!(
            contact.min_clearance_m > 0.0045,
            "{label}: expected at least 4.5 mm sampled clearance, got {} mm",
            contact.min_clearance_m * 1000.0
        );
        match label {
            "neutral" => assert_eq!(motion, 0.0),
            "muscle=1.0" => assert!(motion > 0.010, "{label}: garment motion {motion}"),
            _ => assert!(motion > 0.020, "{label}: garment motion {motion}"),
        }
    }

    // The earlier nearest-rest-vertex transfer (round 8) is the baseline the
    // round-9 direct-field attachment path replaced for the documented fixture.
    let height = studio_shorts_states()[2].1.clone();
    let evaluation = geometry.base.evaluate(&height).unwrap();
    let nearest_displacements = geometry
        .base
        .nearest_vertex_displacements(&evaluation, &geometry.rest)
        .unwrap();
    let nearest_fitted: Vec<Vec3> = geometry
        .rest
        .iter()
        .zip(&nearest_displacements)
        .map(|(position, displacement)| *position + *displacement)
        .collect();
    let nearest_contact = measure_contact(
        &evaluation.vertices,
        geometry.base.indices(),
        &nearest_fitted,
    );
    let nearest_crossings = count_garment_edge_crossings(
        &evaluation.vertices,
        geometry.base.indices(),
        &nearest_fitted,
        &prims,
    );
    let (_, field_fitted) =
        foreplay_persona::body_controls::evaluate_body_controls_with_attachment(
            geometry.base.body_control_base(),
            &height,
            &geometry.rest,
        )
        .unwrap();
    let field_contact =
        measure_contact(&evaluation.vertices, geometry.base.indices(), &field_fitted);
    eprintln!(
        "studio shorts height=+5cm legacy nearest: inside={} min={:.3}mm crossings={} (field-direct min {:.3}mm)",
        nearest_contact.inside,
        nearest_contact.min_clearance_m * 1000.0,
        nearest_crossings,
        field_contact.min_clearance_m * 1000.0
    );
    assert!(
        nearest_crossings > 0,
        "expected the legacy nearest transfer to cross at +5 cm"
    );
    assert!(
        nearest_contact.min_clearance_m < field_contact.min_clearance_m,
        "the direct field should keep at least the legacy clearance"
    );
}

/// The weighted-anchor transfer remains exported as the fallback for a
/// skin-sharing primitive that is not part of the prepared-field batch.
#[test]
fn skin_weighted_anchor_fallback_improves_over_nearest_clearance() {
    let Some(shorts_path) =
        local_mhr_starter_shorts_or_skip("Studio Shorts skin-weighted transfer test")
    else {
        return;
    };
    let bytes = fs::read(&shorts_path).unwrap();
    let geometry = studio_shorts_geometry(&bytes);
    let prims = garment_primitives(&geometry);
    let height = studio_shorts_states()[2].1.clone();
    let evaluation = geometry.base.evaluate(&height).unwrap();
    let body_skin = super::glb::normalized_skin_pairs(&geometry.asset.meshes[0].primitives[0]);
    let garment_skin = super::glb::normalized_skin_pairs(&geometry.asset.meshes[1].primitives[0]);
    assert_eq!(body_skin.len(), geometry.base.vertex_count());
    assert_eq!(garment_skin.len(), geometry.rest.len());

    let nearest_displacements = geometry
        .base
        .nearest_vertex_displacements(&evaluation, &geometry.rest)
        .unwrap();
    let weighted_displacements = geometry
        .base
        .skin_weighted_vertex_displacements(&evaluation, &geometry.rest, &garment_skin, &body_skin)
        .unwrap();
    assert_ne!(weighted_displacements, nearest_displacements);
    let nearest_fitted: Vec<Vec3> = geometry
        .rest
        .iter()
        .zip(&nearest_displacements)
        .map(|(position, displacement)| *position + *displacement)
        .collect();
    let weighted_fitted: Vec<Vec3> = geometry
        .rest
        .iter()
        .zip(&weighted_displacements)
        .map(|(position, displacement)| *position + *displacement)
        .collect();
    let nearest_contact = measure_contact(
        &evaluation.vertices,
        geometry.base.indices(),
        &nearest_fitted,
    );
    let weighted_contact = measure_contact(
        &evaluation.vertices,
        geometry.base.indices(),
        &weighted_fitted,
    );
    let nearest_crossings = count_garment_edge_crossings(
        &evaluation.vertices,
        geometry.base.indices(),
        &nearest_fitted,
        &prims,
    );
    let weighted_crossings = count_garment_edge_crossings(
        &evaluation.vertices,
        geometry.base.indices(),
        &weighted_fitted,
        &prims,
    );
    eprintln!(
        "studio shorts height=+5cm nearer-anchor: inside={} min={:.3}mm crossings={} max_move={:.3}mm",
        weighted_contact.inside,
        weighted_contact.min_clearance_m * 1000.0,
        weighted_crossings,
        measure_motion(&weighted_fitted, &geometry.rest) * 1000.0
    );
    eprintln!(
        "studio shorts height=+5cm nearest: inside={} min={:.3}mm crossings={} max_move={:.3}mm",
        nearest_contact.inside,
        nearest_contact.min_clearance_m * 1000.0,
        nearest_crossings,
        measure_motion(&nearest_fitted, &geometry.rest) * 1000.0
    );
    assert_eq!(
        weighted_contact.inside, 0,
        "skin-weighted transfer must not put garment vertices inside the body"
    );
    assert!(
        weighted_contact.min_clearance_m > nearest_contact.min_clearance_m,
        "skin-weighted transfer should improve clearance over plain nearest: {:.3}mm vs {:.3}mm",
        weighted_contact.min_clearance_m * 1000.0,
        nearest_contact.min_clearance_m * 1000.0
    );
    assert!(
        weighted_crossings <= nearest_crossings,
        "skin-weighted transfer must not add edge crossings ({weighted_crossings} vs {nearest_crossings})"
    );
    assert!(measure_motion(&weighted_fitted, &geometry.rest) > 0.020);
}

#[test]
fn digest_variant_studio_shorts_uses_the_same_generic_prepared_field_path() {
    let Some(shorts_path) =
        local_mhr_starter_shorts_or_skip("Studio Shorts digest-variant transfer test")
    else {
        return;
    };
    let bytes = fs::read(&shorts_path).unwrap();
    let source = gltf::binary::Glb::from_slice(&bytes).unwrap();
    let mut json: serde_json::Value = serde_json::from_slice(&source.json).unwrap();
    json["asset"]["generator"] = "foreplay round-10 digest variant".into();
    let modified = gltf::binary::Glb {
        header: source.header,
        json: std::borrow::Cow::Owned(serde_json::to_vec(&json).unwrap()),
        bin: source.bin,
    }
    .to_vec()
    .unwrap();
    assert_ne!(modified, bytes, "the JSON edit must change the file digest");

    let root = temp_fixture_dir("digest-variant");
    let glb_path = root.join("Hero.glb");
    fs::write(&glb_path, &modified).unwrap();
    let document_path = root.join("Hero.persona.json");
    CharacterDocument::create(&document_path, &glb_path, provenance()).unwrap();
    let mut muscle = BodyControlState::default();
    muscle.set(BodyControlId::BuildMuscleMass, 1.0).unwrap();
    CharacterDocument::publish_body_controls(&document_path, 0, muscle.clone()).unwrap();

    let scene_path = root.join("Cast.fscn");
    let id = NodeId::new(1, 1).unwrap();
    let absent = read_revision(&scene_path, id, 0, None, 0.0);
    let deformed = read_revision(&scene_path, id, 1, None, 0.0);
    assert_eq!(deformed.body_controls.as_ref(), Some(&muscle));
    let summary = deformed.summary.unwrap();
    assert_eq!(summary.moved_vertices, 19_455);
    assert!((summary.max_displacement_m * 1000.0 - 26.885).abs() < 0.05);
    assert_eq!(deformed.draws.len(), 4);
    assert_eq!(deformed.draws[0].positions.len(), 19_455);
    let body_moved = absent.draws[0]
        .positions
        .iter()
        .zip(&deformed.draws[0].positions)
        .filter(|(before, after)| before != after)
        .count();
    assert!(
        body_moved > 10_000,
        "the canonical body still moves: {body_moved}"
    );
    let garment_moved: usize = absent.draws[1..]
        .iter()
        .zip(&deformed.draws[1..])
        .map(|(before, after)| {
            before
                .positions
                .iter()
                .zip(&after.positions)
                .filter(|(before, after)| before != after)
                .count()
        })
        .sum();
    assert!(
        garment_moved > 0,
        "the generic prepared-field path must still move the garment primitives"
    );

    // The digest edit must not change the prepared-field result: the exact
    // and digest-variant Studio Shorts bytes stage to identical draws.
    let exact_root = temp_fixture_dir("digest-exact");
    let exact_glb = exact_root.join("Hero.glb");
    fs::write(&exact_glb, &bytes).unwrap();
    let exact_document = exact_root.join("Hero.persona.json");
    CharacterDocument::create(&exact_document, &exact_glb, provenance()).unwrap();
    CharacterDocument::publish_body_controls(&exact_document, 0, muscle.clone()).unwrap();
    let exact = read_revision(&exact_root.join("Cast.fscn"), id, 1, None, 0.0);
    assert_eq!(
        deformed.draws, exact.draws,
        "the digest variant must get the same prepared-field result as the exact Studio Shorts bytes"
    );

    // And the generic prepared field measures the same clean +5 cm contact as
    // the exact fixture (no particle inside, no garment edge crossing).
    let geometry = studio_shorts_geometry(&modified);
    let prims = garment_primitives(&geometry);
    let height = studio_shorts_states()[2].1.clone();
    let (evaluation, fitted) =
        foreplay_persona::body_controls::evaluate_body_controls_with_attachment(
            geometry.base.body_control_base(),
            &height,
            &geometry.rest,
        )
        .unwrap();
    let contact = measure_contact(&evaluation.vertices, geometry.base.indices(), &fitted);
    let crossings = count_garment_edge_crossings(
        &evaluation.vertices,
        geometry.base.indices(),
        &fitted,
        &prims,
    );
    assert_eq!(
        contact.inside, 0,
        "digest variant: garment vertices inside the body"
    );
    assert_eq!(
        crossings, 0,
        "digest variant: garment edges crossing the body"
    );

    fs::remove_dir_all(root).unwrap();
    fs::remove_dir_all(exact_root).unwrap();
}
