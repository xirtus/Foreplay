// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Cross-example checks over the local MetaHuman Fab packages and the
//! Halloween Creator DCC export.
//!
//! The fixtures are local reference assets and are not required to build or
//! test the crate. Each test returns with a diagnostic when its input is
//! absent. Override the default locations with
//! `FOREPLAY_METAHUMAN_FAB_DIR` and
//! `FOREPLAY_METAHUMAN_HALLOWEEN_DCC`.

use std::fs;
use std::path::{Path, PathBuf};

use foreplay_persona::dna_interchange::DnaInterchangeIndex;
use foreplay_persona::dna_v28::{DnaV28Document, DnaV28Error};
use foreplay_persona::metahuman_dcc::import_dcc;
use serde_json::{Value, json};
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, SUPER_PERSONA_PROJECT_SCHEMA, SuperPersonaProject,
};

const DEFAULT_FAB_DIR: &str = "/Users/xmacbookm5/Projects/rustgames/fab";
const DEFAULT_HALLOWEEN_DCC: &str = "/Users/xmacbookm5/Projects/persona/metahuman/Halloween/DCC";
const DEFAULT_PERSONA_STUDIES_DIR: &str = "/Users/xmacbookm5/Projects/persona";

struct PackageExpectation {
    file: &'static str,
    package_name: &'static str,
    object_path: &'static str,
    package_bytes: u64,
    archive_entries: usize,
    uasset_entries: usize,
    class_count: usize,
}

const PACKAGES: [PackageExpectation; 4] = [
    PackageExpectation {
        file: "halloween.mhpkg",
        package_name: "Halloween",
        object_path: "/Game/Characters/Halloween.Halloween",
        package_bytes: 443_822_314,
        archive_entries: 3,
        uasset_entries: 1,
        class_count: 1,
    },
    PackageExpectation {
        file: "mhc_nr.mhpkg",
        package_name: "MHC_NR",
        object_path: "/Game/MyMetahumans/NR/MHC_NR.MHC_NR",
        package_bytes: 466_988_693,
        archive_entries: 5,
        uasset_entries: 3,
        class_count: 2,
    },
    PackageExpectation {
        file: "skotukeda6.mhpkg",
        package_name: "skotukeda",
        object_path: "/Game/Characters/skotukeda.skotukeda",
        package_bytes: 466_124_166,
        archive_entries: 3,
        uasset_entries: 1,
        class_count: 1,
    },
    PackageExpectation {
        file: "mc_tina.mhpkg",
        package_name: "MC_Tina",
        object_path: "/Game/Tina/MC_Tina.MC_Tina",
        package_bytes: 1_535_073_547,
        archive_entries: 282,
        uasset_entries: 280,
        class_count: 22,
    },
];

fn fab_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("FOREPLAY_METAHUMAN_FAB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_FAB_DIR));
    dir.is_dir().then_some(dir)
}

fn halloween_dcc_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("FOREPLAY_METAHUMAN_HALLOWEEN_DCC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_HALLOWEEN_DCC));
    let complete = dir.join("head.dna").is_file() && dir.join("body.dna").is_file();
    complete.then_some(dir)
}

fn persona_studies_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("FOREPLAY_PERSONA_STUDIES_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_PERSONA_STUDIES_DIR));
    dir.is_dir().then_some(dir)
}

fn files_with_suffix(root: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut result = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_symlink() {
                continue;
            }
            let path = entry.path();
            if file_type.is_dir() {
                // App bundles are build artifacts, not study project folders.
                if path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.ends_with(".app"))
                {
                    continue;
                }
                pending.push(path);
            } else if file_type.is_file() && entry.file_name().to_string_lossy().ends_with(suffix) {
                result.push(path);
            }
        }
    }
    result.sort();
    result
}

fn json_file(path: &Path) -> Value {
    let text =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn assert_glb_magic(path: &Path) {
    let mut magic = [0u8; 4];
    fs::File::open(path)
        .and_then(|mut file| std::io::Read::read_exact(&mut file, &mut magic))
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(&magic, b"glTF", "{} is not a GLB", path.display());
}

fn find_mesh<'a>(
    report: &'a foreplay_persona::metahuman_dcc::DccReport,
    name: &str,
) -> &'a foreplay_persona::metahuman_dcc::DccMeshReport {
    report
        .meshes
        .iter()
        .find(|mesh| mesh.name == name)
        .unwrap_or_else(|| panic!("missing DCC LOD0 mesh {name}"))
}

#[test]
fn local_metahuman_packages_match_the_recorded_suite() {
    let Some(dir) = fab_dir() else {
        eprintln!(
            "skipping local MetaHuman package suite: {DEFAULT_FAB_DIR} is absent; \
             set FOREPLAY_METAHUMAN_FAB_DIR"
        );
        return;
    };

    let mut inspected = 0;
    for expected in &PACKAGES {
        let path = dir.join(expected.file);
        if !path.is_file() {
            foreplay_persona::fixtures::skip_or_fail(&format!("skipping {}: package is absent", path.display()));
            continue;
        }
        inspected += 1;
        let project = SuperPersonaProject::from_package_path(&path, None)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert_eq!(project.schema, SUPER_PERSONA_PROJECT_SCHEMA);

        let inspection = project
            .inspection
            .as_ref()
            .unwrap_or_else(|| panic!("{}: no inspection", path.display()));
        assert_eq!(project.source.package_name, expected.package_name);
        assert_eq!(project.source.object_path, expected.object_path);
        assert_eq!(project.source.asset_type, "Character");
        assert_eq!(project.source.engine_version, "5.8");
        assert_eq!(
            project.source.package_file_bytes,
            Some(expected.package_bytes)
        );
        assert_eq!(inspection.archive_entry_count, expected.archive_entries);
        assert_eq!(inspection.uasset_entry_count, expected.uasset_entries);
        assert_eq!(inspection.class_counts.len(), expected.class_count);
        assert_eq!(inspection.archive_total_bytes, expected.package_bytes);
        assert_eq!(project.source.look_path, None);
        assert!(project.look.is_none());
        assert!(project.identity.is_none());

        let plan = project
            .plan
            .as_ref()
            .expect("plan is built from inspection");
        println!(
            "{}: {} UAssets/{} classes, {} DNA stream(s), {} grooms, {} outfits, {} textures",
            expected.file,
            inspection.uasset_entry_count,
            inspection.class_counts.len(),
            inspection.dna_streams.len(),
            plan.grooms.len(),
            plan.outfits.len(),
            plan.texture_role_counts.total
        );

        match expected.file {
            "halloween.mhpkg" => {
                assert_eq!(inspection.class_counts.get("MetaHumanCharacter"), Some(&1));
                assert!(inspection.dna_streams.is_empty());
                assert!(project.face_dna.is_none());
                assert!(project.body_dna.is_none());
                assert_eq!(plan.texture_role_counts.total, 0);
                assert_eq!(plan.grooms.len(), 0);
                assert_eq!(plan.outfits.len(), 0);
                assert!(
                    project
                        .warnings
                        .iter()
                        .any(|warning| warning.contains("no face DNA asset"))
                );
            }
            "mhc_nr.mhpkg" => {
                assert_eq!(inspection.class_counts.get("MetaHumanCharacter"), Some(&1));
                assert_eq!(inspection.class_counts.get("Texture2D"), Some(&2));
                assert!(inspection.dna_streams.is_empty());
                assert!(project.face_dna.is_none());
                assert!(project.body_dna.is_none());
                assert_eq!(plan.texture_role_counts.total, 2);
                assert_eq!(plan.texture_role_counts.unknown, 2);
                assert_eq!(plan.grooms.len(), 0);
                assert_eq!(plan.outfits.len(), 0);
                let names: Vec<_> = plan
                    .textures
                    .iter()
                    .map(|texture| texture.asset.path.as_str())
                    .collect();
                assert!(names.contains(&"Ref/Base4K.uasset"));
                assert!(names.contains(&"Ref/Normal4K.uasset"));
            }
            "skotukeda6.mhpkg" => {
                assert_eq!(inspection.class_counts.get("MetaHumanCharacter"), Some(&1));
                assert!(inspection.dna_streams.is_empty());
                assert!(project.face_dna.is_none());
                assert!(project.body_dna.is_none());
                assert_eq!(plan.texture_role_counts.total, 0);
                assert_eq!(plan.grooms.len(), 0);
                assert_eq!(plan.outfits.len(), 0);
            }
            "mc_tina.mhpkg" => {
                assert_eq!(inspection.class_counts.get("DNA"), Some(&2));
                assert_eq!(inspection.class_counts.get("GroomAsset"), Some(&3));
                assert_eq!(inspection.class_counts.get("ChaosClothAsset"), Some(&3));
                assert_eq!(inspection.class_counts.get("Texture2D"), Some(&97));
                assert_eq!(inspection.dna_streams.len(), 2);
                assert_eq!(plan.grooms.len(), 3);
                assert_eq!(plan.outfits.len(), 3);
                assert_eq!(plan.texture_role_counts.total, 97);

                let face = project.face_dna.as_ref().expect("face DNA summary");
                assert_eq!(face.version, [2, 8]);
                assert_eq!(face.lod_count, 8);
                assert_eq!(face.joint_count, 870);
                assert_eq!(face.raw_control_count, 263);
                assert_eq!(face.gui_control_count, 174);
                assert_eq!(face.mesh_count, 50);
                assert_eq!(face.lod_summaries[0].mesh_count, 9);
                assert_eq!(face.lod_summaries[0].vertex_position_count, Some(33_845));
                assert_eq!(face.lod_summaries[0].face_count, Some(32_231));
                assert_eq!(face.lod_summaries[7].joint_count, 26);
                assert_eq!(face.lod_summaries[7].mesh_count, 4);
                assert_eq!(face.lod_summaries[7].vertex_position_count, Some(211));
                assert_eq!(
                    face.control_layout
                        .expect("face control layout")
                        .psd_controls,
                    545
                );
                let face_geometry = face.geometry.as_ref().expect("face geometry fingerprint");
                assert_eq!(face_geometry.position_count, 68_744);
                assert_eq!(face_geometry.face_count, 65_820);
                assert_eq!(face_geometry.skin_weight_value_count, 363_935);

                let body = project.body_dna.as_ref().expect("body DNA summary");
                assert_eq!(body.version, [2, 8]);
                assert_eq!(body.lod_count, 4);
                assert_eq!(body.joint_count, 342);
                assert_eq!(body.raw_control_count, 176);
                assert_eq!(body.gui_control_count, 0);
                assert_eq!(body.mesh_count, 4);
                assert_eq!(body.lod_summaries[0].mesh_count, 1);
                assert_eq!(body.lod_summaries[0].vertex_position_count, Some(30_455));
                assert_eq!(body.lod_summaries[0].face_count, Some(30_408));
                assert_eq!(body.lod_summaries[3].joint_count, 40);
                assert_eq!(body.lod_summaries[3].vertex_position_count, Some(985));
                assert_eq!(
                    body.control_layout
                        .expect("body control layout")
                        .rbf_controls,
                    215
                );
                let body_geometry = body.geometry.as_ref().expect("body geometry fingerprint");
                assert_eq!(body_geometry.position_count, 42_390);
                assert_eq!(body_geometry.face_count, 42_376);
                assert_eq!(body_geometry.skin_weight_value_count, 226_426);
            }
            other => panic!("unexpected package expectation: {other}"),
        }
    }
    if inspected == 0 {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping local MetaHuman package suite: no expected packages are present"));
    }
}

#[test]
fn halloween_dcc_dna_is_2_5_and_imports_through_the_creator_path() {
    let Some(dcc) = halloween_dcc_dir() else {
        eprintln!(
            "skipping Halloween DCC suite: {DEFAULT_HALLOWEEN_DCC} has no head.dna/body.dna pair; \
             set FOREPLAY_METAHUMAN_HALLOWEEN_DCC"
        );
        return;
    };
    let head = std::fs::read(dcc.join("head.dna")).expect("read Halloween head.dna");
    let body = std::fs::read(dcc.join("body.dna")).expect("read Halloween body.dna");

    for (part, bytes) in [("head", &head), ("body", &body)] {
        let index = DnaInterchangeIndex::read(bytes)
            .unwrap_or_else(|error| panic!("{part}.dna index: {error}"));
        assert_eq!(index.version, [2, 5]);
        assert_eq!(index.layers.len(), 9);
        assert_eq!(index.byte_len, bytes.len());
        assert_eq!(
            index
                .layers
                .iter()
                .map(|layer| String::from_utf8_lossy(&layer.tag).into_owned())
                .collect::<Vec<_>>(),
            [
                "desc", "defn", "bhvr", "geom", "mlbh", "rbfb", "rbfe", "jbmd", "twsw"
            ]
        );
        println!(
            "{part}.dna: {} bytes, {} layers, index.byte_len {}, tags {:?}",
            bytes.len(),
            index.layers.len(),
            index.byte_len,
            index
                .layers
                .iter()
                .map(|layer| String::from_utf8_lossy(&layer.tag).into_owned())
                .collect::<Vec<_>>()
        );
    }

    // DnaV28Document remains a strict 2.8 decoder. The standalone Creator
    // export is 2.5, so callers must use the Creator DCC import path.
    for (part, bytes) in [("head", &head), ("body", &body)] {
        assert!(
            matches!(
                DnaV28Document::parse(bytes),
                Err(DnaV28Error::UnsupportedFileVersion(2, 5))
            ),
            "expected {part}.dna to be rejected by the strict 2.8 parser"
        );
    }

    let preview = import_dcc(&dcc).unwrap_or_else(|error| panic!("{}: {error}", dcc.display()));
    let report = &preview.report;
    assert_eq!(report.version, [2, 5]);
    assert_eq!(report.body_version, [2, 5]);
    assert_eq!(report.head_lods, 8);
    assert_eq!(report.body_lods, 4);
    assert_eq!(report.head_joints, 870);
    assert_eq!(report.body_joints, 342);
    assert_eq!(report.meshes.len(), 6);
    let head_mesh = find_mesh(report, "head_lod0_mesh");
    assert_eq!((head_mesh.vertices, head_mesh.triangles), (24_408, 48_004));
    let body_mesh = find_mesh(report, "body_lod0_mesh");
    assert_eq!((body_mesh.vertices, body_mesh.triangles), (32_334, 60_816));
    let teeth = find_mesh(report, "teeth_lod0_mesh");
    assert_eq!((teeth.vertices, teeth.triangles), (4_595, 8_350));
    let eye_left = find_mesh(report, "eyeLeft_lod0_mesh");
    assert_eq!((eye_left.vertices, eye_left.triangles), (802, 1_536));
    let eye_right = find_mesh(report, "eyeRight_lod0_mesh");
    assert_eq!((eye_right.vertices, eye_right.triangles), (802, 1_536));
    let cartilage = find_mesh(report, "cartilage_lod0_mesh");
    assert_eq!((cartilage.vertices, cartilage.triangles), (386, 576));
    let vertices: usize = report.meshes.iter().map(|mesh| mesh.vertices).sum();
    let triangles: usize = report.meshes.iter().map(|mesh| mesh.triangles).sum();
    assert_eq!((vertices, triangles), (63_327, 120_818));
    assert_eq!(
        report
            .face_controls
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [
            "Blink both",
            "Jaw open",
            "Gaze left",
            "Gaze right",
            "Gaze up",
            "Gaze down",
        ]
    );
    assert_eq!(report.source_face_blend_shape_channels, 782);
    assert_eq!(
        report.body_pose_clips,
        ["Persona forearm check", "Persona neck check"]
    );
    assert_eq!(report.shared_bind_joints, 27);
    assert!(report.assembly_warning.is_none());
    assert_eq!(
        report.omitted_shader_meshes,
        [
            "saliva_lod0_mesh",
            "eyeshell_lod0_mesh",
            "eyelashes_lod0_mesh",
            "eyeEdge_lod0_mesh",
        ]
    );
    assert!(preview.glb.starts_with(b"glTF"));
    assert!(preview.glb.len() > 1_000_000);
}

#[test]
fn persona_study_character_documents_and_scenes_resolve() {
    let Some(root) = persona_studies_dir() else {
        eprintln!(
            "skipping Persona study suite: {DEFAULT_PERSONA_STUDIES_DIR} is absent; \
             set FOREPLAY_PERSONA_STUDIES_DIR"
        );
        return;
    };
    let documents = files_with_suffix(&root, ".persona.json");
    let scenes = files_with_suffix(&root, ".fscn");
    if documents.is_empty() {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping Persona study suite: no .persona.json documents"));
        return;
    }

    // Thirteen saved character documents at this snapshot, all
    // `foreplay.persona.character/1`: Andreas head rev0/rev1, Andreas body
    // rev0/rev1, performance rev0/rev1, skin scene, the three cast characters,
    // the MHR Motion Study starter, and the two Athletic Cast Motion Studies
    // characters. New documents are also opened by the loop below.
    assert!(documents.len() >= 13, "unexpected Persona study documents");
    assert!(scenes.len() >= 9, "unexpected Persona study scenes");
    let mut opened = 0;
    for path in &documents {
        let document = CharacterDocument::open(path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert!(document.revision() <= 1, "unexpected fixture revision");
        println!(
            "opened {} rev {} with {} controls",
            path.strip_prefix(&root).unwrap_or(path).display(),
            document.revision(),
            document.controls().len()
        );
        opened += 1;
    }
    assert_eq!(opened, documents.len());

    let andreas =
        CharacterDocument::open(&root.join("Andreas Native Head Study/Character.persona.json"))
            .expect("open Andreas latest document");
    assert_eq!(andreas.revision(), 1);
    assert_eq!(andreas.controls().len(), 2);
    assert_eq!(
        andreas.controls().get("face/jaw_width_wider"),
        Some(&0.578125)
    );
    assert_eq!(
        andreas.controls().get("face/nose_width_narrower"),
        Some(&0.640625)
    );

    let performance = CharacterDocument::open(
        &root.join("metahuman/MC Tina - Persona Performance Scene/characters/MC Tina.persona.json"),
    )
    .expect("open MC Tina performance document");
    assert_eq!(performance.revision(), 1);
    assert_eq!(performance.controls().get("face/gaze_right"), Some(&0.0));
    assert_eq!(
        performance.source().sha256,
        "1b50a4305b72ab79ea4d9921e3d2f9c34a703298b29256f37bff6c1c3299a401"
    );
    assert_eq!(performance.source().bytes, 11_230_744);

    let andreas_body =
        CharacterDocument::open(&root.join("Andreas Native Body Study/Character.persona.json"))
            .expect("open Andreas body study document");
    assert_eq!(andreas_body.revision(), 1);
    assert_eq!(andreas_body.controls().len(), 3);
    assert_eq!(
        andreas_body.controls().get("body/fit/forearms_slimmer"),
        Some(&0.75)
    );
    assert_eq!(
        andreas_body.controls().get("body/fit/thighs_fuller"),
        Some(&0.6666667)
    );
    assert_eq!(
        andreas_body.controls().get("body/fit/waist_wider"),
        Some(&0.5833333)
    );
    assert_eq!(andreas_body.source().bytes, 8_759_356);
    assert_eq!(
        andreas_body.source().sha256,
        "3aa50478a79edb3e800042543650f76f165a59ef3b13d7c440355884cc2164d2"
    );

    let athletic = root.join("Persona-Tripo-Cast/Athletic Cast Motion Studies/characters");
    let lean = CharacterDocument::open(&athletic.join("Lean Athletic Woman.persona.json"))
        .expect("open Lean Athletic Woman motion study");
    assert_eq!(lean.revision(), 0);
    assert!(lean.controls().is_empty());
    assert_eq!(
        lean.source().provenance.origin,
        CharacterSourceOrigin::Tripo
    );
    assert_eq!(lean.source().bytes, 34_013_696);
    assert_eq!(
        lean.source().sha256,
        "a45c675fe21b8531fe64dd093d161c5282e38202cd95857a2169d916d2b38109"
    );
    let bodybuilder = CharacterDocument::open(&athletic.join("Bodybuilder Woman.persona.json"))
        .expect("open Bodybuilder Woman motion study");
    assert_eq!(bodybuilder.revision(), 0);
    assert!(bodybuilder.controls().is_empty());
    assert_eq!(
        bodybuilder.source().provenance.origin,
        CharacterSourceOrigin::Tripo
    );
    assert_eq!(bodybuilder.source().bytes, 28_648_708);
    assert_eq!(
        bodybuilder.source().sha256,
        "9262222317d0b18bde89f58823a258becf11bd7a88bc27c54c65fba479079fba"
    );

    let mut references = 0;
    for scene in &scenes {
        let text = fs::read_to_string(scene).expect("read scene");
        let mut document_path: Option<String> = None;
        for line in text.lines() {
            let line = line.trim();
            if let Some(value) = line.strip_prefix("persona_document = ") {
                document_path = Some(value.trim_matches('"').to_owned());
            } else if let Some(value) = line.strip_prefix("persona_document_revision = ") {
                let revision: u64 = value.parse().expect("scene revision is an integer");
                let relative = document_path.take().expect("revision preceded document");
                let (document, source) =
                    CharacterDocument::resolve_scene_reference(scene, &relative, revision)
                        .unwrap_or_else(|error| panic!("{}: {error}", scene.display()));
                assert_eq!(document.revision(), revision);
                assert_eq!(
                    source,
                    document
                        .verified_source_path(&scene.parent().unwrap().join(&relative))
                        .unwrap()
                );
                references += 1;
            } else {
                assert!(
                    document_path.is_none() || !line.starts_with("[node"),
                    "scene node without a document revision"
                );
            }
        }
    }
    assert!(
        references >= 12,
        "unexpected Persona scene document references"
    );
    println!(
        "validated {opened} documents, {references} scene references across {0} scenes",
        scenes.len()
    );
}

#[test]
fn persona_study_receipts_and_authored_outputs_match_the_suite() {
    let Some(root) = persona_studies_dir() else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping Persona study receipt suite: local studies absent"));
        return;
    };

    // Classification: seven study areas carry CharacterDocument files.
    assert!(files_with_suffix(&root, ".glb").len() >= 63);
    assert_eq!(
        files_with_suffix(&root.join("Persona-Tripo-Cast"), ".glb").len(),
        18
    );
    assert_eq!(files_with_suffix(&root.join("tribo"), ".glb").len(), 18);
    assert_eq!(files_with_suffix(&root.join("humanoit"), ".glb").len(), 10);
    assert_eq!(
        files_with_suffix(&root.join("mhr-muscular-study"), ".glb").len(),
        1
    );
    for non_project in [
        "tribo",
        "humanoit",
        "Persona-Recipe-Study",
        "Persona-Blink-Study",
    ] {
        assert!(
            files_with_suffix(&root.join(non_project), ".persona.json").is_empty(),
            "{non_project} unexpectedly has a CharacterDocument"
        );
    }
    for glb in files_with_suffix(&root, ".glb") {
        assert_glb_magic(&glb);
    }

    // MHR starter and its motion study.
    let native = json_file(&root.join("Persona-Native-Starter/receipt.json"));
    assert_eq!(native["source_vertices"], 18_439);
    assert_eq!(native["export_vertices_after_uv_split"], 19_455);
    assert_eq!(native["triangles"], 36_874);
    assert_eq!(native["joints"], 126);
    assert_eq!(native["body_identity_controls"], 20);
    assert_eq!(native["head_identity_controls"], 20);
    assert_eq!(native["hand_identity_controls"], 5);
    assert_eq!(native["expression_controls"], 72);
    assert_eq!(native["pose_correctives"], false);
    let motion =
        json_file(&root.join("Persona-Native-Starter/MHR Motion Study/Motion verification.json"));
    assert_eq!(motion["reports"].as_object().unwrap().len(), 2);
    assert_eq!(motion["reports"]["Planted squat"]["sampled_poses"], 121);
    assert_eq!(motion["reports"]["Right reach"]["sampled_poses"], 121);
    assert_eq!(
        motion["reports"]["Planted squat"]["samples_with_penetrating_shorts"],
        0
    );
    assert_eq!(
        motion["reports"]["Right reach"]["samples_with_penetrating_shorts"],
        0
    );
    assert_eq!(
        motion["face_controls_during_reach_metres"]
            .as_object()
            .unwrap()
            .len(),
        3
    );

    // Andreas native head study.
    let head = json_file(&root.join("Andreas Native Head Study/Editable head receipt.json"));
    assert_eq!(head["source_vertex_count"], 56_742);
    assert_eq!(head["maximum_allowed_error_mm"], 0.01);
    assert_eq!(head["held_out"].as_object().unwrap().len(), 4);
    assert!(
        head["held_out"]
            .as_object()
            .unwrap()
            .values()
            .all(|case| case["max_error_mm"].as_f64().unwrap() <= 0.01)
    );
    let head_caps = json_file(&root.join("Andreas Native Head Study/Native asset capability.json"));
    let head_caps = head_caps.as_array().unwrap();
    assert_eq!(head_caps.len(), 1);
    assert_eq!(head_caps[0]["meshes"], 3);
    assert_eq!(head_caps[0]["joint_counts"][0], 342);
    assert_eq!(head_caps[0]["morphs"], 4);
    assert_eq!(head_caps[0]["clips"], 0);
    let head_compare =
        json_file(&root.join("Andreas Native Head Study/Native render comparison.json"));
    assert_eq!(
        head_compare["neutral_vs_derivative_rest"]["different_pixels"],
        0
    );
    assert!(
        head_compare["native_edit_vs_neutral"]["different_pixels"]
            .as_u64()
            .unwrap()
            > 0
    );
    let head_sampling =
        json_file(&root.join("Andreas Native Head Study/Upstream sampling receipt.json"));
    assert_eq!(head_sampling["headVertices"], 24_049);
    assert_eq!(head_sampling["joints"], 342);

    // Recipe study: archive and upstream geometry receipts, but no CharacterDocument.
    let recipe = json_file(&root.join("Persona-Recipe-Study/Recipe receipt.json"));
    assert_eq!(recipe["archive"]["bytes"], 10_965_386);
    assert_eq!(recipe["character_revision"], 1);
    assert_eq!(recipe["recipe"]["body"]["shoulder"], -6.0);
    assert_eq!(recipe["recipe"]["body"]["waist"], 12.0);
    assert_eq!(recipe["recipe"]["face"]["jawWidth"], 18.0);
    assert_eq!(recipe["recipe"]["hair"]["density"], 8_100);
    assert_eq!(recipe["recipe"]["hair"]["preset"], "waves");
    let upstream = json_file(&root.join("Persona-Recipe-Study/Upstream geometry receipt.json"));
    assert_eq!(upstream["rootTriangles"], 326_460);
    assert_eq!(upstream["fittedWavesCount"], 8_100);
    assert_eq!(upstream["body"]["moved"], 42_307);

    // Blink study: authored GLB plus control/capability and pixel receipts.
    let blink = json_file(&root.join("Persona-Blink-Study/Source preservation.json"));
    assert_eq!(blink["changed_vertices_right_left"], json!([538, 472]));
    assert_eq!(blink["globe_vertices_changed"], 0);
    assert_eq!(blink["restored_source_skins"], 1);
    assert_eq!(blink["different_neutral_render_pixels"], 0);
    assert_eq!(
        blink["different_opposing_half_render_pixels_on_each_wink"],
        0
    );
    let blink_caps = json_file(&root.join("Persona-Blink-Study/Control capability.json"));
    let blink_caps = blink_caps.as_array().unwrap();
    assert_eq!(blink_caps[0]["meshes"], 3);
    assert_eq!(blink_caps[0]["joint_counts"][0], 88);
    assert_eq!(blink_caps[0]["morphs"], 6);
    assert_eq!(blink_caps[0]["gaze"].as_array().unwrap().len(), 4);
    assert_eq!(blink_caps[0]["blink"].as_array().unwrap().len(), 2);
    let aperture = json_file(&root.join("Persona-Blink-Study/Aperture occlusion.json"));
    let aperture = aperture.as_array().unwrap();
    assert_eq!(aperture.len(), 2);
    for side in aperture {
        let closed = side["states"]
            .as_array()
            .unwrap()
            .iter()
            .find(|state| state["state"] == "closed")
            .unwrap();
        assert_eq!(closed["visible_core_iris_samples"], 0);
    }

    // Groom attachment receipts (two different native bindings; same source roots).
    let clay = json_file(&root.join(
        "metahuman/MC Tina - Persona Groom Attachment/MC Tina - MessyWavy Clay Receipt.json",
    ));
    let skin = json_file(&root.join(
        "metahuman/MC Tina - Persona Groom Attachment/MC Tina - MessyWavy Skin Receipt.json",
    ));
    for receipt in [&clay, &skin] {
        assert_eq!(receipt["groups"]["render"]["root_count"], 67_290);
        assert_eq!(receipt["groups"]["guides"]["root_count"], 715);
        assert_eq!(receipt["authored_target"]["mapped_target_vertices"], 2_226);
        assert_eq!(receipt["authored_target"]["max_uv_error"], 0.0);
        assert!(
            receipt["authored_target"]["max_position_error_mm"]
                .as_f64()
                .unwrap()
                < 0.001
        );
    }
    assert_ne!(clay["native_binding_sha256"], skin["native_binding_sha256"]);
    for name in [
        "MC Tina - MessyWavy Clay.pgbind",
        "MC Tina - MessyWavy Skin.pgbind",
    ] {
        assert!(
            root.join("metahuman/MC Tina - Persona Groom Attachment")
                .join(name)
                .is_file()
        );
    }

    // Authored skin: mixed DNA 2.5 head/2.8 body and hash-preserving outputs.
    let material = json_file(
        &root.join("metahuman/MC Tina - Persona Skin Preview/Material Binding Receipt.json"),
    );
    assert_eq!(material["authored_dna"]["head"]["version"], json!([2, 5]));
    assert_eq!(material["authored_dna"]["body"]["version"], json!([2, 8]));
    assert_eq!(material["position_buffers_unchanged"], 6);
    assert_eq!(
        material["outputs"]["MC Tina - Authored Skin GLB.glb"]["bytes"],
        11_230_744
    );
    assert_eq!(
        material["outputs"]["MC Tina - Authored Skin GLB.glb"]["sha256"],
        "1b50a4305b72ab79ea4d9921e3d2f9c34a703298b29256f37bff6c1c3299a401"
    );

    let takes = root.join("metahuman/MC Tina - Persona Performance Scene/takes");
    assert_eq!(
        json_file(
            &takes.join("98ef845e0bd3f4aa981e902f9cbb2f484538e36191233390856cb6502d7e172e.json")
        )["samples"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    assert_eq!(
        json_file(
            &takes.join("fffdfaef40610d17652a9c228d5254ea1031bb2a9f36eeb418df945c3f52e0b9.json")
        )["samples"]
            .as_array()
            .unwrap()
            .len(),
        72
    );

    let athletic =
        json_file(&root.join("Persona-Tripo-Cast/Athletic Cast Motion Studies/Verification.json"));
    let studies = athletic["studies"].as_array().unwrap();
    assert_eq!(studies.len(), 2);
    assert_eq!(studies[0]["clip"], "Athletic planted squat");
    assert_eq!(studies[1]["clip"], "Athletic right reach");
    for study in studies {
        assert_eq!(study["sampled_poses"], 121);
        assert_eq!(study["returned_body_drift_units"], 0.0);
        assert_eq!(study["returned_eye_drift_units"], 0.0);
    }

    let body_basis = json_file(&root.join("Andreas Native Body Study/Body basis receipt.json"));
    assert_eq!(body_basis["source_vertex_count"], 56_742);
    assert_eq!(body_basis["source_joint_count"], 342);
    assert_eq!(body_basis["source_BIN_prefix_bytes"], 4_560_672);
    assert_eq!(body_basis["clip"], "Humanoit flex and counterpose");
    assert_eq!(body_basis["clip_tracks"], 62);
    assert_eq!(body_basis["morphs"].as_array().unwrap().len(), 6);
    assert_eq!(body_basis["rest_tolerance_mm"], 0.01);
    assert_eq!(body_basis["pose_delta_tolerance_mm"], 0.5);
    assert_eq!(body_basis["poses"].as_object().unwrap().len(), 3);
    for pose in body_basis["poses"].as_object().unwrap().values() {
        assert_eq!(pose["samples"].as_object().unwrap().len(), 8);
    }
    let body_caps = json_file(&root.join("Andreas Native Body Study/Native asset capability.json"));
    let body_caps = body_caps.as_array().unwrap();
    assert_eq!(body_caps[0]["meshes"], 3);
    assert_eq!(body_caps[0]["joint_counts"][0], 342);
    assert_eq!(body_caps[0]["clips"], 1);
    assert_eq!(body_caps[0]["morphs"], 6);

    // MHR muscular regional fit and the bald-female authored Tripo variants.
    let fit = json_file(&root.join("mhr-muscular-study/fit-receipt.json"));
    assert_eq!(fit["vertices"], 18_439);
    assert_eq!(fit["triangles"], 36_874);
    assert_eq!(fit["joints"], 126);
    assert_eq!(fit["source_morphs"], 117);
    assert_eq!(fit["fit"].as_array().unwrap().len(), 6);
    let rig = json_file(&root.join("tribo/bald-female-persona/rig-receipt.json"));
    assert_eq!(rig["body_vertices"], 2_531_687);
    assert_eq!(rig["original_faces"], 4_983_820);
    assert_eq!(rig["body_joints"], 65);
    assert_eq!(rig["eye_joints"], 2);
    assert_eq!(rig["rest_positions_unchanged"], true);
    let refined = json_file(&root.join("tribo/bald-female-persona/refined/rig-receipt.json"));
    assert_eq!(refined["orbital_faces_removed"], 1_719);
    assert_eq!(refined["rest_positions_unchanged"], true);
    let torso = json_file(
        &root.join("tribo/bald-female-persona/restored-torso/torso-material-receipt.json"),
    );
    assert_eq!(torso["color"]["core_exact_original_texels"], 5_699_159);
    assert_eq!(torso["color"]["changed_texels"], 3_348_361);
}
