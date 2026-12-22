// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Integration checks over the local MC Tina inspection/look/DNA fixtures.
//! Every test skips (with a diagnostic) when its local reference input is
//! absent; nothing in this file is required to build or run the crate.

use std::path::{Path, PathBuf};

use foreplay_persona::mhpkg::MhpkgInspection;
use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use super_persona::{
    SUPER_PERSONA_PROJECT_FILE, SUPER_PERSONA_PROJECT_SCHEMA, SuperPersonaDnaRole,
    SuperPersonaError, SuperPersonaProject,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

struct McTinaInputs {
    inspection: MhpkgInspection,
    look: MhpkgLookSpec,
    face_dna: Vec<u8>,
    body_dna: Vec<u8>,
}

fn mc_tina_inputs() -> Option<McTinaInputs> {
    let root = repo_root();
    let inspection_path = root.join("port_mounts/persona-mc-tina-inspection.json");
    let look_path = root.join("port_mounts/persona-mc-tina-look.json");
    let face_path = root.join("port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna");
    let body_path =
        root.join("port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna");
    let (Ok(inspection_json), Ok(look_json), Ok(face_dna), Ok(body_dna)) = (
        std::fs::read_to_string(&inspection_path),
        std::fs::read_to_string(&look_path),
        std::fs::read(&face_path),
        std::fs::read(&body_path),
    ) else {
        eprintln!(
            "skipping super-persona MC Tina integration test: local inspection/look/DNA inputs are absent"
        );
        return None;
    };
    let inspection: MhpkgInspection =
        serde_json::from_str(&inspection_json).expect("parse MC Tina inspection JSON");
    let look = MhpkgLookSpec::from_json_str(&look_json).expect("parse MC Tina look JSON");
    Some(McTinaInputs {
        inspection,
        look,
        face_dna,
        body_dna,
    })
}

fn reference_package() -> Option<PathBuf> {
    let from_env = std::env::var_os("MHPKG_MC_TINA_PATH").map(PathBuf::from);
    let fallback = PathBuf::from("/Users/xmacbookm5/Projects/rustgames/fab/mc_tina.mhpkg");
    from_env
        .filter(|path| path.is_file())
        .or_else(|| fallback.is_file().then_some(fallback))
}

#[test]
fn mc_tina_inspection_look_project_round_trip() {
    let Some(inputs) = mc_tina_inputs() else {
        return;
    };
    let project = SuperPersonaProject::from_inspection(
        inputs.inspection,
        Some(inputs.look),
        Some(&inputs.face_dna),
        Some(&inputs.body_dna),
    )
    .expect("build MC Tina project from saved inspection + DNA bytes");

    assert_eq!(project.schema, SUPER_PERSONA_PROJECT_SCHEMA);
    assert_eq!(project.source.package_name, "MC_Tina");
    assert_eq!(project.source.object_path, "/Game/Tina/MC_Tina.MC_Tina");
    assert_eq!(project.source.asset_type, "Character");
    assert_eq!(project.source.engine_version, "5.8");
    assert!(project.plan.is_some());
    assert!(project.inspection.is_some());
    assert!(
        project
            .warnings
            .iter()
            .any(|warning| warning.contains("heuristic"))
    );

    let identity = project
        .identity
        .as_ref()
        .expect("look identity was resolved");
    assert_eq!(identity.live_selections.len(), 4);
    assert_eq!(identity.resolved_live_selection_count(), 4);
    assert_eq!(identity.log_derived_missing.len(), 2);
    assert_eq!(identity.unresolved_collection_items.len(), 9);
    assert_eq!(identity.collection_item_count, 16);

    let face = project.face_dna.as_ref().expect("face summary");
    assert_eq!(face.role, SuperPersonaDnaRole::Face);
    assert_eq!(face.lod_count, 8);
    assert_eq!(face.joint_count, 870);
    assert_eq!(face.raw_control_count, 263);
    assert_eq!(face.gui_control_count, 174);
    assert_eq!(face.animated_map_count, 82);
    assert_eq!(face.mesh_count, 50);
    assert_eq!(face.rbf_solver_count, 1);
    assert_eq!(face.rbf_pose_count, 38);
    assert_eq!(face.twist_count, 0);
    assert_eq!(face.swing_count, 0);
    assert_eq!(face.layer_count, 11);
    assert_eq!(face.stream_offset, Some(2136));
    assert_eq!(face.stream_byte_len, Some(11_046_526));
    assert!(
        face.asset_path
            .as_ref()
            .is_some_and(|path| path.ends_with("SKM_Face_DNA.uasset"))
    );
    let face_layout = face.control_layout.expect("face control layout");
    assert_eq!(face_layout.raw_controls, 263);
    assert_eq!(face_layout.psd_controls, 545);
    assert_eq!(face_layout.ml_controls, 0);
    assert_eq!(face_layout.rbf_controls, 18);
    let face_capabilities = face.capabilities.as_ref().expect("face capabilities");
    assert!(face_capabilities.psd && face_capabilities.rbf && face_capabilities.joints);
    assert!(face_capabilities.animated_maps);
    assert!(face_capabilities.blend_shapes);
    let face_geometry = face.geometry.as_ref().expect("face geometry fingerprint");
    assert_eq!(face_geometry.mesh_count, 50);
    assert_eq!(face_geometry.position_count, 68_744);
    assert_eq!(face_geometry.texture_coordinate_count, 71_170);
    assert_eq!(face_geometry.normal_count, 68_744);
    assert_eq!(face_geometry.vertex_layout_count, 71_170);
    assert_eq!(face_geometry.face_count, 65_820);
    assert_eq!(face_geometry.face_index_count, 260_488);
    assert_eq!(face_geometry.skin_weight_set_count, 68_744);
    assert_eq!(face_geometry.skin_weight_value_count, 363_935);
    assert_eq!(face.lod_summaries.len(), 8);
    assert_eq!(face.lod_summaries[0].joint_count, 840);
    assert_eq!(face.lod_summaries[0].mesh_count, 9);
    assert_eq!(face.lod_summaries[0].vertex_position_count, Some(33_845));
    assert_eq!(face.lod_summaries[0].face_count, Some(32_231));
    assert_eq!(face.lod_summaries[7].vertex_position_count, Some(211));
    assert_eq!(face.layers.len(), 11);
    assert_eq!(face.layers[0].tag, "desc");

    let body = project.body_dna.as_ref().expect("body summary");
    assert_eq!(body.role, SuperPersonaDnaRole::Body);
    assert_eq!(body.lod_count, 4);
    assert_eq!(body.joint_count, 342);
    assert_eq!(body.raw_control_count, 176);
    assert_eq!(body.gui_control_count, 0);
    assert_eq!(body.animated_map_count, 0);
    assert_eq!(body.mesh_count, 4);
    assert_eq!(body.rbf_solver_count, 72);
    assert_eq!(body.rbf_pose_count, 215);
    assert_eq!(body.twist_count, 8);
    assert_eq!(body.swing_count, 8);
    assert_eq!(body.layer_count, 11);
    assert_eq!(body.stream_offset, Some(2238));
    assert_eq!(body.stream_byte_len, Some(4_563_067));
    let body_layout = body.control_layout.expect("body control layout");
    assert_eq!(body_layout.raw_controls, 176);
    assert_eq!(body_layout.psd_controls, 0);
    assert_eq!(body_layout.ml_controls, 0);
    assert_eq!(body_layout.rbf_controls, 215);
    let body_capabilities = body.capabilities.as_ref().expect("body capabilities");
    assert!(body_capabilities.rbf && body_capabilities.joints && body_capabilities.animated_maps);
    assert!(body_capabilities.blend_shapes);
    let body_geometry = body.geometry.as_ref().expect("body geometry fingerprint");
    assert_eq!(body_geometry.mesh_count, 4);
    assert_eq!(body_geometry.position_count, 42_390);
    assert_eq!(body_geometry.texture_coordinate_count, 46_115);
    assert_eq!(body_geometry.normal_count, 42_390);
    assert_eq!(body_geometry.vertex_layout_count, 46_115);
    assert_eq!(body_geometry.face_count, 42_376);
    assert_eq!(body_geometry.face_index_count, 169_348);
    assert_eq!(body.lod_summaries.len(), 4);
    assert_eq!(body.lod_summaries[0].vertex_position_count, Some(30_455));
    assert_eq!(body.lod_summaries[1].vertex_position_count, Some(7_622));
    assert_eq!(body.lod_summaries[2].vertex_position_count, Some(3_328));
    assert_eq!(body.lod_summaries[3].vertex_position_count, Some(985));

    assert_eq!(
        project.dna_summary(SuperPersonaDnaRole::Face).unwrap(),
        face
    );
    assert_eq!(
        project.dna_summary(SuperPersonaDnaRole::Body).unwrap(),
        body
    );

    let summary_text = project.render_summary();
    assert!(summary_text.contains("Super Persona project"));
    assert!(summary_text.contains("face DNA: 8 LODs, 870 joints"));
    assert!(summary_text.contains("body DNA: 4 LODs, 342 joints"));

    // JSON round-trip.
    let json = project.to_json_pretty().expect("serialize project");
    assert!(
        json.len() < 2_000_000,
        "project JSON unexpectedly large: {}",
        json.len()
    );
    let parsed = SuperPersonaProject::from_json_str(&json).expect("parse project JSON");
    assert_eq!(parsed, project);
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(value["schema"], SUPER_PERSONA_PROJECT_SCHEMA);
    assert!(value["face_dna"]["geometry"].get("positions").is_none());
    assert!(value["body_dna"]["geometry"].get("positions").is_none());

    let mut wrong_schema = value;
    wrong_schema["schema"] = serde_json::Value::String("foreplay.super-persona/999".into());
    let error = SuperPersonaProject::from_json_str(&wrong_schema.to_string()).unwrap_err();
    assert!(matches!(error, SuperPersonaError::UnsupportedSchema { .. }));

    // Bounded project file write/read.
    let out_dir = std::env::temp_dir().join(format!(
        "super-persona-integration-{}-{}",
        std::process::id(),
        std::thread::current()
            .name()
            .unwrap_or("test")
            .replace("::", "_")
    ));
    let _ = std::fs::remove_dir_all(&out_dir);
    let written = project.write_project_file(&out_dir).unwrap();
    assert_eq!(written.file_name().unwrap(), SUPER_PERSONA_PROJECT_FILE);
    let reread = SuperPersonaProject::from_json_path(&written).unwrap();
    assert_eq!(reread, project);
    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn package_path_builds_project_if_reference_package_present() {
    let Some(package_path) = reference_package() else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping super-persona package-path test: local mc_tina.mhpkg is absent"));
        return;
    };
    let look_path = repo_root().join("port_mounts/persona-mc-tina-look.json");
    let look = look_path.is_file().then_some(look_path.as_path());
    let project = SuperPersonaProject::from_package_path(&package_path, look)
        .expect("build project from real mhpkg");
    assert_eq!(project.schema, SUPER_PERSONA_PROJECT_SCHEMA);
    assert_eq!(project.source.package_name, "MC_Tina");
    assert_eq!(
        project.source.package_path.as_deref(),
        Some(package_path.display().to_string().as_str())
    );
    assert_eq!(
        project.source.package_file_bytes,
        Some(std::fs::metadata(&package_path).unwrap().len())
    );
    assert!(project.face_dna.is_some());
    assert!(project.body_dna.is_some());
    assert_eq!(
        project.face_dna.as_ref().unwrap().stream_byte_len,
        Some(11_046_526)
    );
    assert_eq!(
        project.body_dna.as_ref().unwrap().stream_byte_len,
        Some(4_563_067)
    );
    if look.is_some() {
        assert!(project.look.is_some());
        assert!(project.identity.is_some());
    }
    let json = project.to_json_pretty().unwrap();
    let parsed = SuperPersonaProject::from_json_str(&json).unwrap();
    assert_eq!(parsed, project);
}
