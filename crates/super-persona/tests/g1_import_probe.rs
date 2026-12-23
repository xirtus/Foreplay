// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Round-19 G1 negative-path probe: an unsupported DNA file version must be a
//! typed facade error, not a panic or a silent empty summary.

use std::path::{Path, PathBuf};
use std::process::Command;

use foreplay_persona::dna_v28::{DnaV28Document, DnaV28Error};
use foreplay_persona::mhpkg::MhpkgInspection;
use foreplay_persona::mhpkg_look::MhpkgLookSpec;
use sha2::{Digest, Sha256};
use super_persona::{SuperPersonaError, SuperPersonaProject};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

const REOPEN_INPUT: &str = "G1_REOPEN_CHILD_INPUT";
const REOPEN_OUTPUT: &str = "G1_REOPEN_CHILD_OUTPUT";

fn reference_package() -> Option<PathBuf> {
    let from_env = std::env::var_os("MHPKG_MC_TINA_PATH").map(PathBuf::from);
    let fallback = PathBuf::from("/Users/xmacbookm5/Projects/rustgames/fab/mc_tina.mhpkg");
    from_env
        .filter(|path| path.is_file())
        .or_else(|| fallback.is_file().then_some(fallback))
}

fn sha256_file(path: &Path) -> String {
    use std::io::Read;
    let mut file = std::fs::File::open(path).unwrap();
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer).unwrap();
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    format!("{:x}", hasher.finalize())
}

#[test]
fn unsupported_dna_version_is_typed_error_through_from_inspection() {
    let root = repo_root();
    let inspection_path = root.join("port_mounts/persona-mc-tina-inspection.json");
    let face_path = root.join("port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna");
    let (Ok(inspection_json), Ok(mut face)) = (
        std::fs::read_to_string(&inspection_path),
        std::fs::read(&face_path),
    ) else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping G1 DNA negative probe: local MC Tina DNA/inspection inputs are absent"));
        return;
    };
    let inspection: MhpkgInspection =
        serde_json::from_str(&inspection_json).expect("parse MC Tina inspection JSON");
    assert_eq!(&face[..4], b"DNA\0");
    assert_eq!(
        (face[4], face[6]),
        (2, 8),
        "fixture must be a DNA 2.8 header"
    );
    face[6] = 9; // DNA 2.9: index remains valid, file version is unsupported

    assert_eq!(
        DnaV28Document::parse(&face).unwrap_err(),
        DnaV28Error::UnsupportedFileVersion(2, 9)
    );
    let error = SuperPersonaProject::from_inspection(inspection, None, Some(&face), None)
        .expect_err("unsupported DNA version must not be silently accepted");
    match error {
        SuperPersonaError::Dna { role, source } => {
            assert_eq!(role, "face");
            assert_eq!(source, DnaV28Error::UnsupportedFileVersion(2, 9));
        }
        other => panic!("expected typed SuperPersonaError::Dna, got {other:?}"),
    }
}

#[test]
fn missing_look_texture_override_is_reported_unresolved_and_report_is_explicit() {
    let root = repo_root();
    let inspection_path = root.join("port_mounts/persona-mc-tina-inspection.json");
    let look_path = root.join("port_mounts/persona-mc-tina-look.json");
    let (Ok(inspection_json), Ok(look_text)) = (
        std::fs::read_to_string(&inspection_path),
        std::fs::read_to_string(&look_path),
    ) else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping G1 look-warning probe: local fixtures are absent"));
        return;
    };
    let inspection: MhpkgInspection = serde_json::from_str(&inspection_json).unwrap();
    let look = MhpkgLookSpec::from_json_str(&look_text).unwrap();

    let baseline =
        SuperPersonaProject::from_inspection(inspection.clone(), Some(look.clone()), None, None)
            .unwrap();
    assert!(
        baseline
            .warnings
            .iter()
            .any(|warning| warning
                .contains("unresolved look texture override body.Body_Underwear_Mask")),
        "baseline external engine override must be reported: {:?}",
        baseline.warnings
    );
    let report = look.import_report();
    assert_eq!(report.active_fields, vec!["skin_settings.freckles.density"]);
    assert!(
        report
            .unsupported_fields
            .iter()
            .any(|field| field == "eyes_settings")
    );
    assert_eq!(baseline.look_import_report.as_ref(), Some(&report));

    let mut changed = look;
    changed
        .skin_settings
        .texture_material_overrides
        .texture_overrides
        .body
        .insert(
            "Body_Basecolor".to_string(),
            Some("/Game/Tina/Tex/Body/Definitely_Missing_From_Archive.uasset".to_string()),
        );
    let changed_project =
        SuperPersonaProject::from_inspection(inspection, Some(changed), None, None).unwrap();
    assert!(changed_project.warnings.iter().any(|warning| {
        warning.contains("unresolved look texture override body.Body_Basecolor")
            && warning.contains("Definitely_Missing_From_Archive")
    }));
}

/// Child mode: read the saved project in a fresh process, reserialize it and
/// exit before the test harness prints anything else.
#[test]
fn save_reopen_in_fresh_process_preserves_project_bytes() {
    if let (Ok(input), Ok(output)) = (std::env::var(REOPEN_INPUT), std::env::var(REOPEN_OUTPUT)) {
        let project = SuperPersonaProject::from_json_path(Path::new(&input))
            .expect("fresh process must reopen the saved project");
        std::fs::write(&output, project.to_json_pretty().unwrap()).unwrap();
        std::process::exit(0);
    }

    let root = repo_root();
    let Some(package) = reference_package() else {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping G1 reopen probe: mc_tina.mhpkg is absent"));
        return;
    };
    let look = root.join("port_mounts/persona-mc-tina-look.json");
    if !look.is_file() {
        foreplay_persona::fixtures::skip_or_fail(&format!("skipping G1 reopen probe: MC Tina look JSON is absent"));
        return;
    }
    let project = SuperPersonaProject::from_package_path(&package, Some(&look))
        .expect("build MC Tina project");
    let dir = std::env::temp_dir().join(format!("g1-reopen-probe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let saved = project.write_project_file(&dir).unwrap();
    let before = std::fs::read(&saved).unwrap();
    let child_output = dir.join("reopened.json");
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "save_reopen_in_fresh_process_preserves_project_bytes",
            "--nocapture",
        ])
        .env(REOPEN_INPUT, &saved)
        .env(REOPEN_OUTPUT, &child_output)
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "fresh-process reopen child failed: {}\n{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    let after = std::fs::read(&child_output).unwrap();
    assert_eq!(
        before, after,
        "fresh-process reopen must reserialize byte-identically"
    );

    let reopened = SuperPersonaProject::from_json_path(&saved).unwrap();
    assert_eq!(reopened, project);
    assert_eq!(
        project.canonical_digest().unwrap(),
        reopened.canonical_digest().unwrap()
    );
    assert_eq!(project.canonical_digest().unwrap().len(), 64);
    assert_eq!(
        project.source.package_sha256.as_deref(),
        Some(sha256_file(&package).as_str())
    );
    assert_eq!(
        project.source.look_sha256.as_deref(),
        Some(sha256_file(&look).as_str())
    );
    let dna_dir = root.join("port_mounts/persona-mc-tina-dna");
    assert_eq!(
        project.source.face_dna_sha256.as_deref(),
        Some(sha256_file(&dna_dir.join("SKM_Face_DNA.dna")).as_str())
    );
    assert_eq!(
        project.source.body_dna_sha256.as_deref(),
        Some(sha256_file(&dna_dir.join("SKM_NewMetaHumanCharacter_BodyMesh_DNA.dna")).as_str())
    );
    assert_eq!(reopened.source, project.source);
    assert_eq!(reopened.warnings, project.warnings);
    assert_eq!(reopened.identity, project.identity);
    assert_eq!(reopened.face_dna, project.face_dna);
    assert_eq!(reopened.body_dna, project.body_dna);

    let cli = Command::new(env!("CARGO_BIN_EXE_super-persona"))
        .args(["open-project", saved.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "open-project CLI failed: {}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let shown: serde_json::Value = serde_json::from_slice(&cli.stdout).unwrap();
    let saved_json: serde_json::Value = serde_json::from_slice(&before).unwrap();
    assert_eq!(shown, saved_json);
    for field in [
        "source",
        "plan",
        "identity",
        "warnings",
        "face_dna",
        "body_dna",
        "look_import_report",
    ] {
        assert!(
            shown.get(field).is_some(),
            "open-project output lacks {field}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
