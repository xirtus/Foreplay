// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! G6-2/G6-3 minimal self-contained Super Persona export package roundtrip.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_assets::PersonaCookedPack;
use foreplay_persona::dna_v28::DnaV28GeometryFingerprint;
use foreplay_persona::mhpkg::MhpkgInspection;
use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use sha2::{Digest, Sha256};
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance, RedistributionClass,
    RightsLedger, RightsPolicy, RightsRecord, SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA,
    SUPER_PERSONA_MATERIAL_DIGEST_SCHEMA, SuperPersonaCapabilities, SuperPersonaCommand,
    SuperPersonaCookInputs, SuperPersonaCookedRole, SuperPersonaDnaRole, SuperPersonaDnaSummary,
    SuperPersonaError, SuperPersonaExportFile, SuperPersonaExportFileRole,
    SuperPersonaExportManifest, SuperPersonaProgram, SuperPersonaProject,
    audit_export_package_reference_bytes, builtin_reference_byte_ledger, evaluation_summary,
    export_revision_package_with_cook, load_revision_package, material_digest,
};

const CHILD_PACKAGE: &str = "SP_EXPORT_CHILD_PACKAGE";
const CHILD_OUTPUT: &str = "SP_EXPORT_CHILD_OUTPUT";

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "super-persona-export-{}-{label}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct Fixture {
    root: PathBuf,
    project: PathBuf,
    source: PathBuf,
    document: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "super-persona-export-fixture-{}-{}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        let project = root.join("project");
        let source = project.join("Assets/Hero GLB.glb");
        let document = project.join("Hero.persona.json");
        fs::create_dir_all(source.parent().unwrap()).unwrap();
        fs::write(
            &source,
            glb(br#"{"asset":{"version":"2.0"},"extras":{"tone":"a"}}"#),
        )
        .unwrap();
        Self {
            root,
            project,
            source,
            document,
        }
    }

    fn provenance(&self) -> CharacterSourceProvenance {
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Humanoit,
            label: "Hero preview export".into(),
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn glb(json: &[u8]) -> Vec<u8> {
    let json_len = json.len().next_multiple_of(4);
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2_u32.to_le_bytes());
    bytes.extend((20 + json_len as u32).to_le_bytes());
    bytes.extend((json_len as u32).to_le_bytes());
    bytes.extend(b"JSON");
    bytes.extend(json);
    bytes.resize(20 + json_len, b' ');
    bytes
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn policy() -> RightsPolicy {
    RightsPolicy::new(["MPL-2.0"])
}

fn good_ledger() -> RightsLedger {
    let mut ledger = RightsLedger::new();
    ledger.insert(RightsRecord::new(
        "assets/hero.glb",
        "MPL-2.0",
        RedistributionClass::Redistributable,
    ));
    ledger
}

fn write_groom_sidecars(fixture: &Fixture) -> (PathBuf, PathBuf) {
    let source = fs::read(&fixture.source).unwrap();
    let digest = Sha256::digest(&source);
    let mut binding = b"PGBIND01".to_vec();
    binding.extend(digest);
    binding.extend([3_u32, 1, 0, 1, 2].into_iter().flat_map(u32::to_le_bytes));
    binding.extend(
        [0.5_f32, 0.25, 0.25, 0.0, 0.0, 0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes),
    );
    let mut curves = b"PGDRAW01".to_vec();
    curves.extend(digest);
    curves.extend(
        [1_u32, 3, 0, 2, 0, 1, 2]
            .into_iter()
            .flat_map(u32::to_le_bytes),
    );
    curves.extend(
        [
            0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, // Triangle
            0.2, 0.3, 0.4, // Tint
            0.0, 0.0, 0.0, 0.00003, // Root
            0.0, 0.0, 0.08, 0.00002, // Tip
        ]
        .into_iter()
        .flat_map(f32::to_le_bytes),
    );
    let binding_file = fixture.project.join("Hair.pgbind");
    let curves_file = fixture.project.join("Hair.pgdraw");
    fs::write(&binding_file, &binding).unwrap();
    fs::write(&curves_file, &curves).unwrap();
    (binding_file, curves_file)
}

fn synthetic_geometry(
    role: SuperPersonaDnaRole,
    joint_count: usize,
    positions: usize,
) -> DnaV28GeometryFingerprint {
    let seed = if role == SuperPersonaDnaRole::Face {
        1u64
    } else {
        9u64
    };
    let faces = positions / 3;
    DnaV28GeometryFingerprint {
        mesh_count: 2,
        position_count: positions,
        positions_fnv1a64: 0x1111_0000 + seed,
        texture_coordinate_count: positions,
        texture_coordinates_fnv1a64: 0x2222_0000 + seed,
        normal_count: positions,
        normals_fnv1a64: 0x3333_0000 + seed,
        vertex_layout_count: positions,
        vertex_layouts_fnv1a64: 0x4444_0000 + seed,
        face_count: faces,
        face_index_count: faces * 3,
        faces_fnv1a64: 0x5555_0000 + seed,
        maximum_influence_per_vertex_sum: 8,
        skin_weight_set_count: positions,
        skin_weight_value_count: positions * 4,
        skin_weight_joint_index_count: positions * 4,
        skin_weights_fnv1a64: 0x6666_0000 + seed,
        blend_shape_target_count: 0,
        blend_shape_delta_count: 0,
        blend_shape_vertex_index_count: 0,
        blend_shape_targets_fnv1a64: 0x7777_0000 + seed + joint_count as u64,
    }
}

fn synthetic_dna_summary(
    role: SuperPersonaDnaRole,
    joint_count: usize,
    positions: usize,
) -> SuperPersonaDnaSummary {
    SuperPersonaDnaSummary {
        role,
        asset_path: Some(format!("synthetic/{}.dna", role.as_str())),
        stream_offset: Some(0),
        stream_byte_len: Some(1024),
        layer_count: 0,
        layers: Vec::new(),
        version: [2, 0],
        descriptor_name: "Synthetic export parity".into(),
        lod_count: 1,
        max_lod: 0,
        joint_count,
        raw_control_count: 11,
        gui_control_count: 7,
        blend_shape_channel_count: if role == SuperPersonaDnaRole::Face {
            4
        } else {
            0
        },
        animated_map_count: 2,
        mesh_count: 2,
        rbf_solver_count: 1,
        rbf_pose_count: 3,
        twist_count: 1,
        swing_count: 2,
        control_layout: None,
        capabilities: Some(SuperPersonaCapabilities {
            psd: true,
            rbf: role == SuperPersonaDnaRole::Body,
            joints: true,
            blend_shapes: role == SuperPersonaDnaRole::Face,
            animated_maps: true,
            limitations: vec!["synthetic test evaluation summary".into()],
        }),
        geometry: Some(synthetic_geometry(role, joint_count, positions)),
        lod_summaries: Vec::new(),
        warnings: Vec::new(),
    }
}

/// A saved program with a groomed CharacterDocument, redistributable rights
/// ledger, and synthetic face/body evaluation summaries.
fn saved_program_with_evaluation() -> (Fixture, SuperPersonaProgram) {
    let fixture = Fixture::new();
    let (binding, curves) = write_groom_sidecars(&fixture);
    let document = CharacterDocument::create_with_authored_groom(
        &fixture.document,
        &fixture.source,
        fixture.provenance(),
        &binding,
        &curves,
    )
    .unwrap();
    let mut program = SuperPersonaProgram::new_project("Export package").unwrap();
    program
        .apply(
            0,
            SuperPersonaCommand::AttachCharacterDocument { document },
            "user",
            Some("attach"),
        )
        .unwrap();
    program
        .apply(
            1,
            SuperPersonaCommand::SetCharacterRightsLedger {
                ledger: good_ledger(),
            },
            "user",
            Some("rights"),
        )
        .unwrap();
    let mut snapshot = program.project().clone();
    snapshot.face_dna = Some(synthetic_dna_summary(SuperPersonaDnaRole::Face, 400, 3_000));
    snapshot.body_dna = Some(synthetic_dna_summary(SuperPersonaDnaRole::Body, 250, 2_000));
    let program = SuperPersonaProgram::from_project(snapshot).unwrap();
    let saved = program.save(&fixture.root.join("saved_program")).unwrap();
    let reopened = SuperPersonaProgram::open(&saved).unwrap();
    (fixture, reopened)
}

fn child_receipt(loaded: &super_persona::SuperPersonaLoadedPackage) -> serde_json::Value {
    serde_json::json!({
        "revision": loaded.program.revision(),
        "canonical_digest": loaded.program.project().canonical_digest().unwrap(),
        "editable_digest": loaded.program.editable_digest().unwrap(),
        "evaluation": loaded.manifest.evaluation,
        "cleared_asset_ids": loaded.manifest.cleared_asset_ids,
        "file_roles": loaded.manifest.files.iter().map(|file| format!("{:?}", file.role)).collect::<Vec<_>>(),
    })
}

#[test]
fn export_package_is_source_tree_free_and_roundtrips_evaluation_summary() {
    if let (Ok(package), Ok(output)) = (std::env::var(CHILD_PACKAGE), std::env::var(CHILD_OUTPUT)) {
        let loaded = load_revision_package(Path::new(&package))
            .expect("fresh child process must load the export package");
        fs::write(
            &output,
            serde_json::to_vec_pretty(&child_receipt(&loaded)).unwrap(),
        )
        .unwrap();
        std::process::exit(0);
    }

    let (fixture, program) = saved_program_with_evaluation();
    let export_root = TempDir::new("roundtrip");
    let package_dir = export_root.path.join("package");
    let policy = policy();
    let evaluation_before = evaluation_summary(program.project()).unwrap();
    assert_eq!(evaluation_before.face.as_ref().unwrap().joint_count, 400);
    assert_eq!(evaluation_before.body.as_ref().unwrap().joint_count, 250);
    assert_eq!(
        evaluation_before
            .face
            .as_ref()
            .unwrap()
            .capabilities
            .as_ref()
            .unwrap()
            .blend_shapes,
        true
    );

    let manifest = program
        .export_revision_package(&policy, &fixture.document, &package_dir)
        .unwrap();
    let byte_audit = audit_export_package_reference_bytes(&package_dir).unwrap();
    assert!(byte_audit.passes());
    assert!(byte_audit.files_checked >= manifest.files.len() + 1);
    assert_eq!(
        byte_audit.ledger_entries,
        builtin_reference_byte_ledger().len()
    );
    assert_eq!(
        manifest.reference_byte_ledger_sha256.as_deref(),
        Some(builtin_reference_byte_ledger().json_sha256())
    );
    assert_eq!(manifest.revision, program.revision());
    assert_eq!(
        manifest.canonical_digest,
        program.project().canonical_digest().unwrap()
    );
    assert_eq!(
        manifest.editable_digest,
        program.project().editable_digest().unwrap()
    );
    assert_eq!(
        manifest.cleared_asset_ids,
        vec!["assets/hero.glb".to_string()]
    );
    assert_eq!(manifest.rights_policy, policy);
    assert_eq!(manifest.evaluation, evaluation_before);
    assert_eq!(manifest.evaluation.evaluated_digest.len(), 64);
    assert_eq!(
        manifest.provenance_digest,
        sha256_hex(&serde_json::to_vec(&manifest.files).unwrap())
    );

    // The package contains every external reference plus project/document.
    let mut roles: Vec<SuperPersonaExportFileRole> =
        manifest.files.iter().map(|file| file.role).collect();
    roles.sort_by_key(|role| format!("{role:?}"));
    roles.dedup();
    for expected in [
        SuperPersonaExportFileRole::Project,
        SuperPersonaExportFileRole::CharacterDocument,
        SuperPersonaExportFileRole::SourceGlb,
        SuperPersonaExportFileRole::AuthoredGroomBinding,
        SuperPersonaExportFileRole::AuthoredGroomCurves,
    ] {
        assert!(
            roles.contains(&expected),
            "manifest is missing file role {expected:?}: {:?}",
            manifest.files
        );
    }
    for file in &manifest.files {
        assert!(file.relative_path.starts_with("project/"), "{file:?}");
        let bytes = fs::read(package_dir.join(&file.relative_path)).unwrap();
        assert_eq!(bytes.len() as u64, file.bytes);
        assert_eq!(sha256_hex(&bytes), file.sha256);
    }
    assert!(package_dir.join("project/Hair.pgbind").is_file());
    assert!(package_dir.join("project/Hair.pgdraw").is_file());
    assert!(package_dir.join("project/Assets/Hero GLB.glb").is_file());

    let expected_receipt = child_receipt_from_program(&program, &manifest);

    // Delete the complete original source tree before the fresh process runs.
    fs::remove_dir_all(&fixture.root).unwrap();
    let child_output = export_root.path.join("child.json");
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "export_package_is_source_tree_free_and_roundtrips_evaluation_summary",
            "--nocapture",
        ])
        .env(CHILD_PACKAGE, &package_dir)
        .env(CHILD_OUTPUT, &child_output)
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "fresh-process package child failed: {}\n{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    let receipt: serde_json::Value =
        serde_json::from_slice(&fs::read(&child_output).unwrap()).unwrap();
    assert_eq!(receipt, expected_receipt);

    // The same loader in this process also reads only the package (whose
    // original source tree is gone).
    let loaded = load_revision_package(&package_dir).unwrap();
    assert_eq!(loaded.manifest, manifest);
    assert_eq!(loaded.program.revision(), program.revision());
    assert_eq!(loaded.program.project(), program.project());
    assert_eq!(loaded.manifest.evaluation, evaluation_before);
    assert_eq!(
        loaded.manifest.evaluation.evaluated_digest,
        evaluation_before.evaluated_digest
    );
    assert!(
        loaded
            .character_document_path
            .starts_with(loaded.package_root.as_path())
    );
    assert!(loaded.source_glb_path.is_file());
    assert!(loaded.character_document_path.is_file());
    let gate = loaded.program.export_character_document(&policy).unwrap();
    assert_eq!(gate.revision, manifest.revision);
    assert_eq!(gate.canonical_digest, manifest.canonical_digest);

    // Removing an embedded sidecar after export makes the package invalid.
    let curves = loaded.package_root.join("project/Hair.pgdraw");
    let saved_curves = fs::read(&curves).unwrap();
    fs::remove_file(&curves).unwrap();
    assert!(load_revision_package(&loaded.package_root).is_err());
    fs::write(&curves, saved_curves).unwrap();
    assert_eq!(
        load_revision_package(&loaded.package_root)
            .unwrap()
            .manifest,
        manifest
    );
}

fn child_receipt_from_program(
    program: &SuperPersonaProgram,
    manifest: &SuperPersonaExportManifest,
) -> serde_json::Value {
    serde_json::json!({
        "revision": manifest.revision,
        "canonical_digest": program.project().canonical_digest().unwrap(),
        "editable_digest": program.editable_digest().unwrap(),
        "evaluation": manifest.evaluation,
        "cleared_asset_ids": manifest.cleared_asset_ids,
        "file_roles": manifest.files.iter().map(|file| format!("{:?}", file.role)).collect::<Vec<_>>(),
    })
}

#[test]
fn export_precondition_and_load_tamper_checks_fail_closed() {
    let fixture = Fixture::new();
    let document =
        CharacterDocument::create(&fixture.document, &fixture.source, fixture.provenance())
            .unwrap();
    let temp = TempDir::new("tamper");
    let policy = policy();

    // No rights ledger -> the rights gate refuses before writing a package.
    let mut no_rights = SuperPersonaProgram::new_project("No rights").unwrap();
    no_rights
        .apply(
            0,
            SuperPersonaCommand::AttachCharacterDocument {
                document: document.clone(),
            },
            "user",
            None,
        )
        .unwrap();
    let refused_path = temp.path.join("refused-no-rights");
    let error = no_rights
        .export_revision_package(&policy, &fixture.document, &refused_path)
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::RightsViolation(_)));
    assert!(!refused_path.exists());

    let mut unknown = RightsLedger::new();
    unknown.insert(RightsRecord::new(
        "assets/hero.glb",
        "LicenseRef-Not-Known",
        RedistributionClass::Redistributable,
    ));
    let mut bad_rights = SuperPersonaProgram::new_project("Unknown rights").unwrap();
    bad_rights
        .apply(
            0,
            SuperPersonaCommand::AttachCharacterDocument {
                document: document.clone(),
            },
            "user",
            None,
        )
        .unwrap();
    bad_rights
        .apply(
            1,
            SuperPersonaCommand::SetCharacterRightsLedger { ledger: unknown },
            "user",
            None,
        )
        .unwrap();
    let refused_unknown = temp.path.join("refused-unknown");
    let error = bad_rights
        .export_revision_package(&policy, &fixture.document, &refused_unknown)
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::RightsViolation(_)));
    assert!(!refused_unknown.exists());

    let mut good = SuperPersonaProgram::new_project("Good rights").unwrap();
    good.apply(
        0,
        SuperPersonaCommand::AttachCharacterDocument {
            document: document.clone(),
        },
        "user",
        None,
    )
    .unwrap();
    good.apply(
        1,
        SuperPersonaCommand::SetCharacterRightsLedger {
            ledger: good_ledger(),
        },
        "user",
        None,
    )
    .unwrap();
    let package_dir = temp.path.join("package");
    let manifest = good
        .export_revision_package(&policy, &fixture.document, &package_dir)
        .unwrap();

    // Destination already exists: refuse rather than overwrite.
    let error = good
        .export_revision_package(&policy, &fixture.document, &package_dir)
        .unwrap_err();
    assert!(matches!(error, SuperPersonaError::Validation(_)));

    let source_export = package_dir.join("project/Assets/Hero GLB.glb");
    let source_bytes = fs::read(&source_export).unwrap();
    let manifest_path = package_dir.join("super-persona.export.json");
    let original_manifest = fs::read(&manifest_path).unwrap();

    // A tampered source byte fails the manifest hash check.
    let mut tampered = source_bytes.clone();
    *tampered.last_mut().unwrap() ^= 1;
    fs::write(&source_export, &tampered).unwrap();
    assert!(matches!(
        load_revision_package(&package_dir),
        Err(SuperPersonaError::Validation(_))
    ));
    fs::write(&source_export, &source_bytes).unwrap();
    load_revision_package(&package_dir).unwrap();

    // A tampered evaluation summary is caught by the recomputed equality.
    let mut modified: SuperPersonaExportManifest =
        serde_json::from_slice(&original_manifest).unwrap();
    modified.evaluation.evaluated_digest = "0".repeat(64);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&modified).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        load_revision_package(&package_dir),
        Err(SuperPersonaError::Validation(_))
    ));
    fs::write(&manifest_path, &original_manifest).unwrap();

    // A mismatched reference-byte ledger digest in the manifest is rejected.
    let mut modified: SuperPersonaExportManifest =
        serde_json::from_slice(&original_manifest).unwrap();
    modified.reference_byte_ledger_sha256 = Some("0".repeat(64));
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&modified).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        load_revision_package(&package_dir),
        Err(SuperPersonaError::Validation(_))
    ));
    fs::write(&manifest_path, &original_manifest).unwrap();

    // A changed rights policy is re-gated on load and refused typed.
    let mut modified: SuperPersonaExportManifest =
        serde_json::from_slice(&original_manifest).unwrap();
    modified.rights_policy = RightsPolicy::new(["LicenseRef-Other"]);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&modified).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        load_revision_package(&package_dir),
        Err(SuperPersonaError::RightsViolation(_))
    ));
    fs::write(&manifest_path, &original_manifest).unwrap();

    // A manifest path traversal entry is rejected even when the manifest's
    // own provenance digest is recomputed.
    let mut modified: SuperPersonaExportManifest =
        serde_json::from_slice(&original_manifest).unwrap();
    modified.files.push(SuperPersonaExportFile {
        relative_path: "../escape".into(),
        sha256: "0".repeat(64),
        bytes: 0,
        role: SuperPersonaExportFileRole::Project,
    });
    modified.provenance_digest = sha256_hex(&serde_json::to_vec(&modified.files).unwrap());
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&modified).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        load_revision_package(&package_dir),
        Err(SuperPersonaError::Validation(_))
    ));
    fs::write(&manifest_path, &original_manifest).unwrap();
    assert_eq!(
        load_revision_package(&package_dir).unwrap().manifest,
        manifest
    );
}

const R48_CHILD_PACKAGE: &str = "SP_EXPORT_R48_PACKAGE";
const R48_CHILD_OUTPUT: &str = "SP_EXPORT_R48_OUTPUT";

#[test]
fn round48_export_material_digest_and_cooked_fppers01_fresh_load() {
    if let (Ok(package), Ok(output)) = (
        std::env::var(R48_CHILD_PACKAGE),
        std::env::var(R48_CHILD_OUTPUT),
    ) {
        let loaded = load_revision_package(Path::new(&package))
            .expect("round48 fresh child must load the package only");
        let receipt = serde_json::json!({
            "revision": loaded.program.revision(),
            "canonical_digest": loaded.program.project().canonical_digest().unwrap(),
            "evaluation": loaded.manifest.evaluation,
            "material": loaded.manifest.material,
            "cooked": loaded.manifest.cooked,
            "file_roles": loaded.manifest.files.iter().map(|file| format!("{:?}", file.role)).collect::<Vec<_>>(),
        });
        fs::write(&output, serde_json::to_vec_pretty(&receipt).unwrap()).unwrap();
        std::process::exit(0);
    }

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let inspection_text =
        fs::read_to_string(root.join("port_mounts/persona-mc-tina-inspection.json"));
    let look_text = fs::read_to_string(root.join("port_mounts/persona-mc-tina-look.json"));
    let face_bytes = fs::read(root.join("port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna"));
    let body_bytes = fs::read(
        root.join("port_mounts/persona-mc-tina-dna/SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna"),
    );
    let (Ok(inspection_text), Ok(look_text), Ok(face_bytes), Ok(body_bytes)) =
        (inspection_text, look_text, face_bytes, body_bytes)
    else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping round48 export provenance test: local MC Tina fixtures are absent"));
        return;
    };
    let inspection: MhpkgInspection = serde_json::from_str(&inspection_text).unwrap();
    let look = MhpkgLookSpec::from_json_str(&look_text).unwrap();
    let base_project = SuperPersonaProject::from_inspection(
        inspection,
        Some(look),
        Some(&face_bytes),
        Some(&body_bytes),
    )
    .unwrap();
    assert!(base_project.look.is_some());
    assert!(base_project.plan.is_some());
    assert!(base_project.face_dna.is_some());
    assert!(base_project.body_dna.is_some());
    assert_eq!(
        base_project.source.face_dna_sha256.as_deref(),
        Some(sha256_hex(&face_bytes).as_str())
    );
    assert_eq!(
        base_project.source.body_dna_sha256.as_deref(),
        Some(sha256_hex(&body_bytes).as_str())
    );

    // Real evaluated logical material digest from the MC Tina look, runtime
    // look document, preview params and final texture-key resolution.
    let material = material_digest(&base_project).unwrap().unwrap();
    assert_eq!(material.schema, SUPER_PERSONA_MATERIAL_DIGEST_SCHEMA);
    assert_eq!(material.material_digest.len(), 64);
    assert_eq!(material.look_spec_digest.len(), 64);
    assert_eq!(material.runtime_look_digest.len(), 64);
    assert_eq!(material.preview_params_digest.len(), 64);
    assert_eq!(material.preview_summary_digest.len(), 64);
    assert_eq!(material.texture_key_resolution_digest.len(), 64);
    assert_eq!(material.counts.look_layers, 26);
    assert_eq!(material.counts.texture_roles, 13);
    assert_eq!(material.counts.active_fields, 158);
    assert_eq!(material.counts.inactive_fields, 201);
    assert_eq!(material.counts.face_logical_keys, 9);
    assert_eq!(material.counts.body_logical_keys, 11);
    assert_eq!(material.counts.explicit_overrides, 5);
    assert_eq!(material.counts.high_resolution_slots, 15);
    assert_eq!(material.counts.unresolved_high_resolution_slots, 0);
    assert_eq!(material.counts.unsupported_parameters, 1);
    assert_eq!(material.counts.preview_applied_fields, 4);
    assert_eq!(material.counts.preview_unsupported_fields, 146);
    assert!(
        material
            .limitations
            .iter()
            .any(|line| line.contains("not a rendered-pixel"))
    );
    // No look -> no material digest; no fabricated digest is invented.
    let no_look = SuperPersonaProgram::new_project("No look").unwrap();
    assert_eq!(material_digest(no_look.project()).unwrap(), None);

    let fixture = Fixture::new();
    let document =
        CharacterDocument::create(&fixture.document, &fixture.source, fixture.provenance())
            .unwrap();
    let mut program = SuperPersonaProgram::from_project(base_project.clone()).unwrap();
    program
        .apply(
            0,
            SuperPersonaCommand::AttachCharacterDocument { document },
            "user",
            None,
        )
        .unwrap();
    program
        .apply(
            1,
            SuperPersonaCommand::SetCharacterRightsLedger {
                ledger: good_ledger(),
            },
            "user",
            None,
        )
        .unwrap();
    let saved = program.save(&fixture.root.join("saved_program")).unwrap();
    let program = SuperPersonaProgram::open(&saved).unwrap();
    assert_eq!(
        material_digest(program.project()).unwrap().unwrap(),
        material
    );

    let export_root = TempDir::new("round48");
    let package_dir = export_root.path.join("package");
    let manifest = program
        .export_revision_package_with_cook(
            &policy(),
            &fixture.document,
            &package_dir,
            SuperPersonaCookInputs {
                face_dna_v28: Some(&face_bytes),
                body_dna_v28: Some(&body_bytes),
            },
        )
        .unwrap();
    assert_eq!(manifest.schema, SUPER_PERSONA_EXPORT_PACKAGE_SCHEMA);
    assert_eq!(manifest.material, Some(material.clone()));
    assert_eq!(
        material_digest(program.project()).unwrap(),
        manifest.material
    );

    // Native FPPERS01 packs cooked with the existing v2.8 cook path from the
    // supplied raw DNA bytes matched to the saved project source hashes.
    assert_eq!(manifest.cooked.packs.len(), 2);
    assert!(manifest.cooked.unavailable_reason.is_none());
    assert!(!manifest.cooked.byte_level_zero_ue_eula_verified);
    assert!(
        manifest
            .cooked
            .limitations
            .iter()
            .any(|line| line.contains("metadata-token checks"))
    );
    let roles: Vec<SuperPersonaCookedRole> = manifest
        .cooked
        .packs
        .iter()
        .map(|entry| entry.role)
        .collect();
    assert_eq!(
        roles,
        vec![SuperPersonaCookedRole::Face, SuperPersonaCookedRole::Body]
    );
    for entry in &manifest.cooked.packs {
        assert_eq!(
            entry.pack_file,
            format!("cooked/{}.fppers", entry.role.as_str())
        );
        assert_eq!(entry.format_version, foreplay_assets::PERSONA_PACK_VERSION);
        assert_eq!(entry.metadata_provenance_check_passed, true);
        assert_eq!(entry.pack_metadata_clean_room_verified, true);
        assert_eq!(entry.pack_metadata_zero_ue_eula, true);
        let expected_sha = match entry.role {
            SuperPersonaCookedRole::Face => sha256_hex(&face_bytes),
            SuperPersonaCookedRole::Body => sha256_hex(&body_bytes),
        };
        assert_eq!(entry.source_dna_sha256, expected_sha);
        assert_eq!(
            entry.source_dna_bytes,
            match entry.role {
                SuperPersonaCookedRole::Face => face_bytes.len() as u64,
                SuperPersonaCookedRole::Body => body_bytes.len() as u64,
            }
        );
        let file = manifest
            .files
            .iter()
            .find(|file| file.relative_path == entry.pack_file)
            .unwrap();
        assert_eq!(file.role, SuperPersonaExportFileRole::CookedPersonaPack);
        assert_eq!(file.sha256, entry.pack_sha256);
        assert_eq!(file.bytes, entry.pack_bytes);
        let pack_bytes = fs::read(package_dir.join(&entry.pack_file)).unwrap();
        assert_eq!(sha256_hex(&pack_bytes), entry.pack_sha256);
        let pack = PersonaCookedPack::from_bytes(&pack_bytes).unwrap();
        assert!(pack.verify_zero_ue_eula_provenance().is_ok());
        assert_eq!(pack.identity_hash, entry.pack_identity_hash);
        assert_eq!(pack.provenance.source_dna_sha256, entry.source_dna_sha256);
        assert_eq!(pack.provenance.joint_names.len(), entry.joint_count);
        assert_eq!(pack.provenance.mesh_names.len(), entry.mesh_count);
        assert_eq!(pack.provenance.mesh_vertex_counts, entry.mesh_vertex_counts);
        assert_eq!(
            pack.provenance.blendshape_delta_count,
            entry.blendshape_delta_count
        );
        let dna = pack.dna_v28.as_deref().unwrap();
        assert_eq!(sha256_hex(dna), entry.source_dna_sha256);
        assert_eq!(dna.len() as u64, entry.source_dna_bytes);
        assert!(entry.pack_bytes > entry.source_dna_bytes);
    }

    // Without raw DNA bytes the manifest still carries the same real material
    // digest but no invented pack: the cooked provenance section says why.
    let no_cook_dir = export_root.path.join("package-no-dna");
    let no_cook = program
        .export_revision_package(&policy(), &fixture.document, &no_cook_dir)
        .unwrap();
    assert_eq!(no_cook.material, manifest.material);
    assert!(no_cook.cooked.packs.is_empty());
    assert!(no_cook.cooked.unavailable_reason.is_some());
    assert!(
        !no_cook
            .files
            .iter()
            .any(|file| file.role == SuperPersonaExportFileRole::CookedPersonaPack)
    );
    assert!(!no_cook_dir.join("cooked").exists());

    // Supplied DNA bytes must hash-match the saved source; mismatch is atomic.
    let wrong_dir = export_root.path.join("package-wrong-dna");
    let mut wrong_dna = face_bytes.clone();
    wrong_dna[0] ^= 1;
    let error = export_revision_package_with_cook(
        &program,
        &policy(),
        &fixture.document,
        &wrong_dir,
        SuperPersonaCookInputs {
            face_dna_v28: Some(&wrong_dna),
            body_dna_v28: None,
        },
    )
    .unwrap_err();
    assert!(matches!(error, SuperPersonaError::DeterminismMismatch(_)));
    assert!(!wrong_dir.exists());

    let expected_child = serde_json::json!({
        "revision": manifest.revision,
        "canonical_digest": manifest.canonical_digest,
        "evaluation": manifest.evaluation,
        "material": manifest.material,
        "cooked": manifest.cooked,
        "file_roles": manifest.files.iter().map(|file| format!("{:?}", file.role)).collect::<Vec<_>>(),
    });

    // Delete the complete temp source tree, then let a fresh child process
    // load the package only (including re-cooking both FPPERS01 packs).
    fs::remove_dir_all(&fixture.root).unwrap();
    let child_output = export_root.path.join("child.json");
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "round48_export_material_digest_and_cooked_fppers01_fresh_load",
            "--nocapture",
        ])
        .env(R48_CHILD_PACKAGE, &package_dir)
        .env(R48_CHILD_OUTPUT, &child_output)
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "round48 fresh child failed: {}\n{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    let receipt: serde_json::Value =
        serde_json::from_slice(&fs::read(&child_output).unwrap()).unwrap();
    assert_eq!(receipt, expected_child);

    let loaded = load_revision_package(&package_dir).unwrap();
    assert_eq!(loaded.manifest, manifest);
    assert_eq!(loaded.manifest.material, Some(material));
    assert_eq!(loaded.manifest.cooked.packs.len(), 2);
    assert_eq!(loaded.program.project(), program.project());

    // Material digest and cooked bytes are verified on load; tampering fails.
    let manifest_path = package_dir.join(super_persona::SUPER_PERSONA_EXPORT_MANIFEST_FILE);
    let original_manifest = fs::read(&manifest_path).unwrap();
    let mut modified: SuperPersonaExportManifest =
        serde_json::from_slice(&original_manifest).unwrap();
    modified.material.as_mut().unwrap().material_digest = "0".repeat(64);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&modified).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        load_revision_package(&package_dir),
        Err(SuperPersonaError::Validation(_))
    ));
    fs::write(&manifest_path, &original_manifest).unwrap();

    let pack_path = package_dir.join(&manifest.cooked.packs[0].pack_file);
    let original_pack = fs::read(&pack_path).unwrap();
    let mut tampered = original_pack.clone();
    tampered[20] ^= 1;
    fs::write(&pack_path, &tampered).unwrap();
    assert!(matches!(
        load_revision_package(&package_dir),
        Err(SuperPersonaError::Validation(_))
    ));
    fs::write(&pack_path, &original_pack).unwrap();
    assert_eq!(
        load_revision_package(&package_dir).unwrap().manifest,
        manifest
    );
}
