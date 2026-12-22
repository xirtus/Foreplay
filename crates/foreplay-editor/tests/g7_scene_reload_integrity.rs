// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! G7-1 scene/reload integrity roundtrip (round 51).
//!
//! Studio places one published CharacterDocument revision through the real
//! `scene_placement_command` -> pending flag -> `consume_super_persona_scene_placement`
//! -> `ForeplayEditorApp::execute_command` path. The scene is saved with
//! `to_fscn_string`, reopened from disk, the placed node is deleted with an
//! `EditorCommand::RemoveNode` and restored with the editor undo journal.
//! After the undo the resolved CharacterDocument digest, revision, controls and
//! the persisted selected-LOD scene reference must equal the attached state.
//! A Player `PortablePersonaScene::load` of the reopened scene must then stage
//! the same revision/controls/selected tier.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use foreplay_editor::ForeplayEditorApp;
use foreplay_editor::persona_studio::consume_super_persona_scene_placement;
use foreplay_ir::{EditorCommand, IrScene, IrValue};
use foreplay_persona::PersonaLodTier;
use foreplay_player::portable_persona::PortablePersonaScene;
use sha2::{Digest, Sha256};
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance, SuperPersonaProgram,
};

fn temp_dir() -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "foreplay-g7-1-scene-reload-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// The tiny triangle-with-one-morph-target GLB used by the Player's own
/// portable-persona tests. It is generated here so this test has no external
/// fixture or MHR-starter dependency and always runs.
fn triangle_glb() -> Vec<u8> {
    let positions = [-0.4_f32, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0, 0.0];
    let deltas = [0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0];
    let json = br#"{
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],
        "meshes":[{"extras":{"targetNames":["Gaze right"]},"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}]}]}],
        "buffers":[{"byteLength":72}],
        "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":36}],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-0.4,0,0],"max":[0.4,1,0]},
            {"bufferView":1,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0.5,0,0]}
        ]
    }"#;
    let mut bin = Vec::new();
    for value in positions.into_iter().chain(deltas) {
        bin.extend(value.to_le_bytes());
    }
    glb_wrap(json, &bin)
}

/// Builds a glTF 2.0 binary container with one JSON chunk and one BIN chunk
/// (both 4-byte aligned) around the given JSON bytes and BIN payload.
fn glb_wrap(json: &[u8], bin: &[u8]) -> Vec<u8> {
    let json_len = json.len().next_multiple_of(4);
    let bin_len = bin.len().next_multiple_of(4);
    let total = 12 + 8 + json_len + 8 + bin_len;
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2_u32.to_le_bytes());
    bytes.extend((total as u32).to_le_bytes());
    bytes.extend((json_len as u32).to_le_bytes());
    bytes.extend(b"JSON");
    bytes.extend(json);
    bytes.resize(bytes.len() + (json_len - json.len()), b' ');
    bytes.extend((bin_len as u32).to_le_bytes());
    bytes.extend(b"BIN\0");
    bytes.extend(bin);
    bytes.resize(total, 0);
    bytes
}

/// Exact character digest: SHA-256 over the compact canonical JSON
/// serialization of the resolved CharacterDocument. This is the stable
/// identity we check across scene save/reopen, delete+undo and Player reload.
fn character_digest(document: &CharacterDocument) -> String {
    let json = serde_json::to_string(document).expect("CharacterDocument serializes");
    format!("{:x}", Sha256::digest(json.as_bytes()))
}

#[test]
fn g7_1_scene_placement_reload_delete_undo_and_player_reload_preserve_character() {
    let dir = temp_dir();

    // A published CharacterDocument revision with non-default authored state:
    // one face control override at revision 1.
    let glb_path = dir.join("Hero.glb");
    fs::write(&glb_path, triangle_glb()).unwrap();
    let document_path = dir.join("Hero.persona.json");
    CharacterDocument::create(
        &document_path,
        &glb_path,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Local,
            label: "G7-1 scene reload hero".into(),
        },
    )
    .unwrap();
    let controls = BTreeMap::from([("face/gaze_right".to_string(), 0.4_f32)]);
    let document = CharacterDocument::publish_controls(&document_path, 0, controls.clone()).unwrap();
    assert_eq!(document.revision(), 1);
    assert_eq!(document.controls(), &controls);
    let document_digest = character_digest(&document);

    let project_file = SuperPersonaProgram::new_project("G7-1 scene reload project")
        .unwrap()
        .save(&dir)
        .unwrap();
    let scene_file = dir.join("G7-1.fscn");

    let mut app = ForeplayEditorApp::new("G7-1 scene reload");
    app.open_scenes[app.active_scene_index].file_path =
        Some(scene_file.to_string_lossy().into_owned());
    app.persona_studio_panel
        .open_super_persona_project(&project_file)
        .unwrap();
    app.persona_studio_panel
        .attach_super_persona_character_document(&document_path)
        .unwrap();
    app.persona_studio_panel
        .super_persona
        .set_selected_lod(PersonaLodTier::NearLod1);
    assert_eq!(
        app.persona_studio_panel.super_persona.selected_lod(),
        PersonaLodTier::NearLod1
    );

    // --- 1. place the attached published revision through EditorCommand --------
    let command = app
        .persona_studio_panel
        .super_persona
        .scene_placement_command(&app.session.tree.active_scene, &scene_file)
        .unwrap();
    let EditorCommand::InsertNode { node: inserted } = &command else {
        panic!("Super Persona placement must be an EditorCommand::InsertNode");
    };
    assert_eq!(
        inserted.properties.get("persona_document"),
        Some(&IrValue::String("Hero.persona.json".into()))
    );
    assert_eq!(
        inserted.properties.get("persona_document_revision"),
        Some(&IrValue::I64(1))
    );
    assert_eq!(
        inserted.properties.get("persona_lod_tier"),
        Some(&IrValue::String("NearLod1".into()))
    );
    let node_id = inserted.id;
    assert!(app.session.tree.active_scene.nodes.is_empty());
    assert_eq!(app.command_history_count, 0);

    app.persona_studio_panel.super_persona_place_pending = true;
    let placed = consume_super_persona_scene_placement(&mut app)
        .unwrap()
        .expect("a placement request was pending");
    assert_eq!(placed, node_id);
    assert_eq!(app.selected_node, Some(node_id));
    assert_eq!(app.command_history_count, 1);
    let node_after_place = app.session.tree.active_scene.nodes.get(&node_id).unwrap().clone();
    assert_eq!(&node_after_place, inserted);

    // --- 2. save the scene to disk and reopen it -------------------------------
    let saved_text = app.session.tree.active_scene.to_fscn_string();
    fs::write(&scene_file, &saved_text).unwrap();
    let reopened_text = fs::read_to_string(&scene_file).unwrap();
    let reopened_scene = IrScene::from_fscn_str(&reopened_text).unwrap();
    assert_eq!(reopened_scene, app.session.tree.active_scene);
    let reopened_node = reopened_scene.nodes.get(&node_id).unwrap().clone();
    assert_eq!(reopened_node, node_after_place);

    // A fresh editor on the reopened scene: its undo journal starts empty.
    let mut reopened_app = ForeplayEditorApp::new("G7-1 scene reload reopened");
    reopened_app.open_scenes[reopened_app.active_scene_index].file_path =
        Some(scene_file.to_string_lossy().into_owned());
    reopened_app.session.tree.active_scene = reopened_scene.clone();
    assert_eq!(reopened_app.command_history_count, 0);

    // --- 3. delete the placed node via EditorCommand and undo it ---------------
    reopened_app.execute_command(EditorCommand::RemoveNode {
        node: reopened_node.clone(),
    });
    assert!(reopened_app.session.tree.active_scene.nodes.get(&node_id).is_none());
    assert_eq!(reopened_app.command_history_count, 1);

    reopened_app.undo();
    assert_eq!(reopened_app.command_history_count, 1);
    let restored = reopened_app
        .session
        .tree
        .active_scene
        .nodes
        .get(&node_id)
        .expect("undo restores the deleted placed node")
        .clone();
    assert_eq!(restored, node_after_place);
    assert_eq!(
        reopened_app.session.tree.active_scene.to_fscn_string(),
        saved_text,
        "undo restores the exact saved scene byte text"
    );

    // --- 4. verify exact character digest / selected LOD / state --------------
    assert_eq!(
        restored.properties.get("persona_lod_tier"),
        Some(&IrValue::String("NearLod1".into()))
    );
    let relative = match restored.properties.get("persona_document") {
        Some(IrValue::String(relative)) => relative.clone(),
        other => panic!("persona_document must be a string, got {other:?}"),
    };
    let revision = match restored.properties.get("persona_document_revision") {
        Some(IrValue::I64(revision)) => *revision as u64,
        other => panic!("persona_document_revision must be I64, got {other:?}"),
    };
    assert_eq!(revision, 1);
    let (resolved, source_path) =
        CharacterDocument::resolve_scene_reference(&scene_file, &relative, revision).unwrap();
    assert!(source_path.exists());
    assert_eq!(&resolved, &document);
    assert_eq!(character_digest(&resolved), document_digest);
    assert_eq!(resolved.revision(), 1);
    assert_eq!(resolved.controls(), &controls);

    // --- 5. Player reload preserves digest-derived state and selected LOD -----
    let staged = PortablePersonaScene::load(
        &scene_file,
        &reopened_app.session.tree.active_scene,
    )
    .unwrap();
    let instance = staged.instances().get(&node_id).expect(
        "the reopened, undone scene reference loads as a portable persona instance",
    );
    assert_eq!(instance.revision, revision);
    assert_eq!(instance.controls, controls);
    assert_eq!(instance.body_controls.as_ref(), document.body_controls());
    assert_eq!(instance.lod_tier, PersonaLodTier::NearLod1);
    assert_eq!(instance.selected_clip(), None);
    assert_eq!(instance.selected_take(), None);

    // The selected tier in the scene reference is validated, not guessed: an
    // unknown tier name must be rejected at Player load.
    let mut bad_scene = reopened_app.session.tree.active_scene.clone();
    bad_scene
        .nodes
        .get_mut(&node_id)
        .unwrap()
        .properties
        .insert(
            "persona_lod_tier".into(),
            IrValue::String("UltraLod9".into()),
        );
    let error = PortablePersonaScene::load(&scene_file, &bad_scene).unwrap_err();
    assert!(error.contains("persona_lod_tier"), "{error}");

    let _ = fs::remove_dir_all(&dir);
}
