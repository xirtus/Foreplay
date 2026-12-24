use std::{
    collections::BTreeMap,
    fs::{self, File},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use foreplay_persona::humanoit_project::HumanoitProject;
use serde_json::{Value, json};
use super_persona::{
    CharacterDocument,
    humanoit_handoff::{
        ExportPose, HandoffError, MappingStatus, checkout_recipe, inspect, publish, save_project,
        save_recipe, verify,
    },
};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "persona-humanoit-test-{}-{number}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn source_glb(names: &[&str]) -> Vec<u8> {
    let mut doc = serde_json::to_vec(&json!({
        "asset": {"version":"2.0"},
        "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
        "meshes":[{
            "extras":{"targetNames":names},
            "primitives":[{
                "attributes":{"POSITION":0},
                "targets":names.iter().map(|_| json!({"POSITION":1})).collect::<Vec<Value>>()
            }]
        }],
        "buffers":[{"byteLength":72}],
        "bufferViews":[{"buffer":0,"byteLength":72}],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,2,0]},
            {"bufferView":0,"byteOffset":36,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[0.2,0,0]}
        ]
    })).unwrap();
    doc.resize(doc.len().next_multiple_of(4), b' ');
    let positions = [
        0.0_f32, 0., 0., 1., 0., 0., 0., 2., 0., 0., 0., 0., 0., 0., 0., 0.2, 0., 0.,
    ];
    let mesh = positions
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    let mut glb = b"glTF".to_vec();
    glb.extend(2u32.to_le_bytes());
    glb.extend(((28 + doc.len() + mesh.len()) as u32).to_le_bytes());
    glb.extend((doc.len() as u32).to_le_bytes());
    glb.extend(b"JSON");
    glb.extend(doc);
    glb.extend((mesh.len() as u32).to_le_bytes());
    glb.extend(b"BIN\0");
    glb.extend(mesh);
    glb
}

#[test]
fn neutral_export_maps_control_directions_and_reopens_the_pinned_revision() {
    let fixture = Fixture::new();
    let project_file = fixture.0.join("source.humanoit");
    let source_file = fixture.0.join("original.glb");
    let archive = br#"{"version":3,"name":"Fixture","head":{"expression":{"lookX":-0.4,"lookY":0.75,"blink":0.25,"smile":0.5,"jawOpen":2}},"look":{"skinRoughness":52},"targets":{"neck":8}}"#;
    fs::write(&project_file, archive).unwrap();
    let source = source_glb(&[
        "Gaze left",
        "Gaze down",
        "Gaze up",
        "Blink both",
        "Jaw open",
    ]);
    fs::write(&source_file, &source).unwrap();
    let original = inspect(
        &project_file,
        &source_file,
        ExportPose::PreserveExportedPose,
    )
    .unwrap();
    assert!(original.applied_controls.is_empty());
    assert!(
        original
            .mappings
            .iter()
            .any(|m| m.setting == "lookX" && m.status == MappingStatus::KeptExportedPose)
    );
    let folder = fixture.0.join("publication");
    let report = publish(
        &project_file,
        &source_file,
        &folder,
        ExportPose::NeutralExport,
    )
    .unwrap();
    assert_eq!(report.character_revision, Some(1));
    assert_eq!(
        report.applied_controls,
        BTreeMap::from([
            ("face/blink_both".into(), 0.25),
            ("face/gaze_left".into(), 0.4),
            ("face/gaze_up".into(), 0.75),
        ])
    );
    assert!(
        report
            .mappings
            .iter()
            .any(|m| m.setting == "smile" && m.status == MappingStatus::Unsupported)
    );
    assert!(
        report
            .mappings
            .iter()
            .any(|m| m.setting == "jawOpen" && m.status == MappingStatus::OutOfRange)
    );
    assert!(
        report
            .preserved_only
            .iter()
            .any(|label| label == "body targets")
    );
    let path = folder.join("Character.persona.json");
    CharacterDocument::publish_controls(
        &path,
        1,
        BTreeMap::from([("face/blink_both".into(), 0.5)]),
    )
    .unwrap();
    let moved = fixture.0.join("moved");
    fs::rename(folder, &moved).unwrap();
    assert_eq!(verify(&moved).unwrap(), report);
    let edited = fixture.0.join("edited.humanoit");
    let export = save_project(&moved, &edited).unwrap();
    assert_eq!(export.character_revision, 2);
    assert_eq!(
        export.expression_edits,
        BTreeMap::from([
            ("blink".into(), 0.5),
            ("lookX".into(), 0.0),
            ("lookY".into(), 0.0)
        ])
    );
    let reopened = HumanoitProject::read(File::open(&edited).unwrap()).unwrap();
    assert_eq!(reopened.document["look"]["skinRoughness"], 52);
    assert_eq!(reopened.document["targets"]["neck"], 8);
    assert_eq!(reopened.document["head"]["expression"]["smile"], 0.5);
    assert_eq!(reopened.document["head"]["expression"]["jawOpen"], 2);
    assert_eq!(
        inspect(&edited, &source_file, ExportPose::NeutralExport)
            .unwrap()
            .applied_controls,
        BTreeMap::from([("face/blink_both".into(), 0.5)])
    );
    let saved = fs::read(&edited).unwrap();
    assert!(save_project(&moved, &edited).is_err());
    assert_eq!(fs::read(&edited).unwrap(), saved);
    assert_eq!(fs::read(moved.join("Source.humanoit")).unwrap(), archive);
    assert_eq!(fs::read(moved.join("Character.glb")).unwrap(), source);
    assert_eq!(fs::read(project_file).unwrap(), archive);
    assert_eq!(fs::read(source_file).unwrap(), source);
}

#[test]
fn save_project_rejects_opposing_weights_and_context_that_cannot_round_trip() {
    let fixture = Fixture::new();
    let project = fixture.0.join("project.humanoit");
    let glb = fixture.0.join("source.glb");
    fs::write(
        &project,
        br#"{"version":3,"preset":"neutral","head":{"expression":{}}}"#,
    )
    .unwrap();
    fs::write(
        &glb,
        source_glb(&["Gaze right", "Gaze left", "Blink both", "Blink left"]),
    )
    .unwrap();
    let folder = fixture.0.join("neutral");
    publish(&project, &glb, &folder, ExportPose::NeutralExport).unwrap();
    let doc = folder.join("Character.persona.json");
    let output = fixture.0.join("edited.humanoit");
    CharacterDocument::publish_controls(
        &doc,
        0,
        BTreeMap::from([
            ("face/gaze_right".into(), 0.3),
            ("face/gaze_left".into(), 0.3),
        ]),
    )
    .unwrap();
    assert!(
        save_project(&folder, &output)
            .unwrap_err()
            .to_string()
            .contains("lookX")
    );
    CharacterDocument::publish_controls(
        &doc,
        1,
        BTreeMap::from([
            ("face/blink_both".into(), 0.3),
            ("face/blink_left".into(), 0.3),
        ]),
    )
    .unwrap();
    assert!(
        save_project(&folder, &output)
            .unwrap_err()
            .to_string()
            .contains("blink")
    );
    let posed = fixture.0.join("posed");
    publish(&project, &glb, &posed, ExportPose::PreserveExportedPose).unwrap();
    assert!(
        save_project(&posed, &output)
            .unwrap_err()
            .to_string()
            .contains("neutral-export")
    );
    assert!(!output.exists());
}

#[test]
#[ignore = "requires an actual local paired .humanoit and rigged GLB with four gaze controls"]
fn local_humanoit_archive_round_trips_real_gaze_and_keeps_full_recipe() {
    let archive = PathBuf::from(std::env::var_os("PERSONA_HUMANOIT_ARCHIVE").unwrap());
    let glb = PathBuf::from(std::env::var_os("PERSONA_HUMANOIT_GLB").unwrap());
    let original_archive = fs::read(&archive).unwrap();
    let fixture = Fixture::new();
    let folder = fixture.0.join("original");
    let source = publish(&archive, &glb, &folder, ExportPose::NeutralExport).unwrap();
    assert!(source.applied_controls.is_empty());
    let wanted = BTreeMap::from([
        ("face/gaze_left".into(), 0.375),
        ("face/gaze_up".into(), 0.625),
    ]);
    let document = CharacterDocument::publish_controls(
        &folder.join("Character.persona.json"),
        source.character_revision.unwrap(),
        wanted.clone(),
    )
    .unwrap();
    let output = fixture.0.join("edited.humanoit");
    let saved = save_project(&folder, &output).unwrap();
    assert_eq!(saved.character_revision, document.revision());
    assert_eq!(
        saved.expression_edits,
        BTreeMap::from([("lookX".into(), -0.375), ("lookY".into(), 0.625)])
    );
    let edited = HumanoitProject::read(File::open(&output).unwrap()).unwrap();
    let template = HumanoitProject::read(File::open(&archive).unwrap()).unwrap();
    let mut expected_recipe = template.document;
    expected_recipe["head"]["expression"] = json!({"lookX": -0.375, "lookY": 0.625});
    assert_eq!(edited.document, expected_recipe);
    assert!(template.attachments.len() >= 2);
    for (slot, original) in template.attachments {
        assert_eq!(edited.attachments[&slot].id, original.id);
        assert_eq!(edited.attachments[&slot].bytes(), original.bytes());
    }
    assert_eq!(edited.wardrobe, template.wardrobe);
    assert_eq!(edited.faces, template.faces);
    assert_eq!(edited.lips, template.lips);
    assert_eq!(edited.thumbnail, template.thumbnail);
    let restored = fixture.0.join("restored");
    assert_eq!(
        publish(&output, &glb, &restored, ExportPose::NeutralExport)
            .unwrap()
            .applied_controls,
        wanted
    );
    assert_eq!(verify(&restored).unwrap().applied_controls, wanted);
    assert_eq!(verify(&folder).unwrap(), source);
    assert_eq!(fs::read(&archive).unwrap(), original_archive);
}

#[test]
fn reports_raw_conflicts_and_missing_or_ambiguous_export_targets() {
    let fixture = Fixture::new();
    let project = fixture.0.join("test.humanoit");
    let glb = fixture.0.join("test.glb");
    fs::write(&project, br#"{"version":3,"preset":"neutral","head":{"rawExpression":{"eyeLookRightL":0.2},"expression":{"lookX":0.5,"lookY":-0.8,"blink":0.6}}}"#).unwrap();
    fs::write(&glb, source_glb(&["Gaze right", "Blink", "Blink both"])).unwrap();
    let report = inspect(&project, &glb, ExportPose::NeutralExport).unwrap();
    assert!(report.applied_controls.is_empty());
    assert!(
        report
            .mappings
            .iter()
            .any(|m| m.setting == "lookX" && m.status == MappingStatus::RawExpressionOverride)
    );
    assert!(
        report
            .mappings
            .iter()
            .any(|m| m.setting == "lookY" && m.status == MappingStatus::MissingTarget)
    );
    assert!(
        report
            .mappings
            .iter()
            .any(|m| m.setting == "blink" && m.status == MappingStatus::AmbiguousTarget)
    );
}

#[test]
fn does_not_add_bilateral_and_individual_blink_shapes() {
    let fixture = Fixture::new();
    let project = fixture.0.join("test.humanoit");
    let glb = fixture.0.join("test.glb");
    fs::write(
        &project,
        br#"{"version":3,"preset":"neutral","head":{"expression":{"blink":0.6,"blinkL":0.5}}}"#,
    )
    .unwrap();
    fs::write(&glb, source_glb(&["Blink both", "Blink left"])).unwrap();
    let report = inspect(&project, &glb, ExportPose::NeutralExport).unwrap();
    assert!(report.applied_controls.is_empty());
    assert!(
        report
            .mappings
            .iter()
            .all(|mapping| mapping.status == MappingStatus::OverlappingExpressionControls)
    );
}

#[test]
fn checkout_recipe_applies_the_typed_patch_to_a_new_project_and_refuses_stale_revisions() {
    let fixture = Fixture::new();
    let archive = fixture.0.join("project.humanoit");
    let glb = fixture.0.join("character.glb");
    fs::write(
        &archive,
        br##"{"version":3,"engine":"epic","preset":"neutral","look":{"hairColor":"#4f392c"}}"##,
    )
    .unwrap();
    fs::write(&glb, source_glb(&["Gaze left"])).unwrap();
    let folder = fixture.0.join("folder");
    let original = fs::read(&archive).unwrap();
    let pair = publish(&archive, &glb, &folder, ExportPose::PreserveExportedPose).unwrap();
    let edit = fixture.0.join("edit.json");
    let checked = checkout_recipe(&folder, &edit).unwrap();
    assert_eq!(checked.character_revision, 0);
    assert_eq!(
        checked.recipe.hair.unwrap().color.as_deref(),
        Some("#4f392c")
    );
    let mut proposal: Value = serde_json::from_slice(&fs::read(&edit).unwrap()).unwrap();
    proposal["edits"] = json!({"body":{"waist":9},"face":{"jawWidth":-16},"hair":{"preset":"bob"}});
    fs::write(&edit, serde_json::to_vec(&proposal).unwrap()).unwrap();
    let output = fixture.0.join("edited.humanoit");
    let saved = save_recipe(&folder, &edit, &output).unwrap();
    assert_eq!(saved.character_revision, checked.character_revision);
    let edited = HumanoitProject::read(File::open(output).unwrap()).unwrap();
    assert_eq!(edited.document["detail"]["proportions"]["waist"], 9.0);
    assert_eq!(edited.document["head"]["values"]["jawWidth"], -16.0);
    assert_eq!(edited.document["look"]["groom"]["cut"], "bob");
    assert_eq!(verify(&folder).unwrap(), pair);
    assert_eq!(fs::read(&archive).unwrap(), original);

    CharacterDocument::publish_controls(
        &folder.join("Character.persona.json"),
        0,
        BTreeMap::from([("face/gaze_left".into(), 0.25)]),
    )
    .unwrap();
    let stale = fixture.0.join("stale.humanoit");
    assert!(matches!(
        save_recipe(&folder, &edit, &stale),
        Err(HandoffError::StaleRecipe {
            expected: 0,
            current: 1
        })
    ));
    assert!(!stale.exists());
}
