// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! G6-2/G6-3 minimal self-contained Super Persona export package roundtrip.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use foreplay_persona::dna_v28::DnaV28GeometryFingerprint;
use sha2::{Digest, Sha256};
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance, RedistributionClass,
    RightsLedger, RightsPolicy, RightsRecord, SuperPersonaCapabilities, SuperPersonaCommand,
    SuperPersonaDnaRole, SuperPersonaDnaSummary, SuperPersonaError, SuperPersonaExportFile,
    SuperPersonaExportFileRole, SuperPersonaExportManifest, SuperPersonaProgram,
    audit_export_package_reference_bytes, builtin_reference_byte_ledger, evaluation_summary,
    load_revision_package,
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
