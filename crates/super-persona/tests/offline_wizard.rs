// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

use foreplay_persona::provider_jobs::{
    ArtifactFormat, CostEstimate, Operation, Provider, ProviderJobLedger, ProviderStatus,
};
use sha2::{Digest, Sha256};
use super_persona::{
    CharacterDocument, CharacterSourceOrigin, CharacterSourceProvenance,
    wizard::{PersonaWizard, Review, Stage, WizardError},
};

static NEXT: AtomicU64 = AtomicU64::new(0);
const PHOTO: &[u8] = b"\x89PNG\r\n\x1a\nunit-photo";

struct Fixture {
    folder: PathBuf,
    wizard: PathBuf,
    character: PathBuf,
    source: PathBuf,
    photo: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let index = NEXT.fetch_add(1, Ordering::Relaxed);
        let folder = std::env::temp_dir().join(format!(
            "persona-wizard-test-{}-{index}",
            std::process::id()
        ));
        fs::create_dir(&folder).unwrap();
        let wizard = folder.join("Cast.wizard.json");
        let character = folder.join("Hero.persona.json");
        let source = folder.join("Hero.glb");
        let photo = folder.join("Front.png");
        fs::write(&source, glb("A")).unwrap();
        fs::write(&photo, PHOTO).unwrap();
        Self {
            folder,
            wizard,
            character,
            source,
            photo,
        }
    }

    fn put(&self, current: u64, stage: Stage) -> PersonaWizard {
        let source = match stage {
            Stage::Front | Stage::Profile => &self.photo,
            _ => &self.source,
        };
        PersonaWizard::record_local(&self.wizard, current, stage, source, provenance()).unwrap()
    }

    fn approve(&self, current: u64, stage: Stage) -> PersonaWizard {
        PersonaWizard::review(&self.wizard, current, stage, Review::Approved).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.folder);
    }
}

fn provenance() -> CharacterSourceProvenance {
    CharacterSourceProvenance {
        origin: CharacterSourceOrigin::Humanoit,
        label: "Local fixture".into(),
    }
}

fn glb(identity: &str) -> Vec<u8> {
    let json = format!(r#"{{"asset":{{"version":"2.0"}},"extras":{{"identity":"{identity}"}}}}"#);
    let json_len = json.len().next_multiple_of(4);
    let mut bytes = b"glTF".to_vec();
    bytes.extend(2_u32.to_le_bytes());
    bytes.extend((20 + json_len as u32).to_le_bytes());
    bytes.extend((json_len as u32).to_le_bytes());
    bytes.extend(b"JSON");
    bytes.extend(json.into_bytes());
    bytes.resize(20 + json_len, b' ');
    bytes
}

#[test]
fn offline_references_and_assembly_survive_restart_and_publish() {
    let fixture = Fixture::new();
    let initial = PersonaWizard::create(&fixture.wizard, "Local cast").unwrap();
    assert_eq!(initial.pending_inputs(), [Stage::Body]);
    fixture.put(0, Stage::Front);
    fixture.approve(1, Stage::Front);
    fixture.put(2, Stage::Profile);
    fixture.approve(3, Stage::Profile);
    fixture.put(4, Stage::Body);
    fixture.put(5, Stage::Assembly);
    assert!(
        matches!(PersonaWizard::review(&fixture.wizard, 6, Stage::Assembly, Review::Approved),
        Err(WizardError::ReviewRequired(stages)) if stages == [Stage::Body])
    );
    fixture.approve(6, Stage::Body);
    let ready = fixture.approve(7, Stage::Assembly);
    assert_eq!(PersonaWizard::open(&fixture.wizard).unwrap(), ready);
    assert!(matches!(
        PersonaWizard::publish(&fixture.wizard, 7, &fixture.character),
        Err(WizardError::Conflict {
            expected: 7,
            current: 8
        })
    ));
    let character = PersonaWizard::publish(&fixture.wizard, 8, &fixture.character).unwrap();
    assert_eq!(
        CharacterDocument::open(&fixture.character).unwrap(),
        character
    );
    assert_eq!(
        character.source().sha256,
        ready.stages[&Stage::Assembly].sha256
    );
    assert_eq!(character.source().relative_path, "Hero.glb");
    assert_eq!(fs::read(&fixture.source).unwrap(), glb("A"));
}

#[test]
fn changed_artifact_and_new_component_require_review() {
    let fixture = Fixture::new();
    PersonaWizard::create(&fixture.wizard, "Local cast").unwrap();
    fixture.put(0, Stage::Body);
    fixture.approve(1, Stage::Body);
    fixture.put(2, Stage::Assembly);
    fixture.approve(3, Stage::Assembly);
    fixture.put(4, Stage::Hair);
    assert_eq!(
        PersonaWizard::open(&fixture.wizard).unwrap().stages[&Stage::Assembly].review,
        Review::Pending
    );
    let cleared = PersonaWizard::clear(&fixture.wizard, 5, Stage::Hair).unwrap();
    assert!(cleared.pending_inputs().is_empty());
    let ready = fixture.approve(6, Stage::Assembly);
    fs::write(&fixture.source, glb("B")).unwrap();
    assert!(matches!(
        PersonaWizard::publish(&fixture.wizard, ready.revision, &fixture.character),
        Err(WizardError::Changed(Stage::Body))
    ));
    assert!(!fixture.character.exists());
    let receipt = &ready.stages[&Stage::Assembly];
    assert!(
        CharacterDocument::create_verified(
            &fixture.character,
            &fixture.source,
            provenance(),
            &receipt.sha256,
            receipt.bytes,
        )
        .is_err()
    );
    assert!(!fixture.character.exists());
}

#[test]
fn provider_result_matches_project_stage_and_download_receipt() {
    let fixture = Fixture::new();
    let initial = PersonaWizard::create(&fixture.wizard, "Local cast").unwrap();
    let request = b"reviewed offline preview";
    let mut ledger = ProviderJobLedger::default();
    let digest = ledger
        .draft(
            "preview",
            foreplay_persona::provider_jobs::ProviderRequest {
                provider: Provider::NanoBanana,
                operation: Operation::ImagePreview,
                project: initial.project_id.clone(),
                payload_digest: format!("{:x}", Sha256::digest(request)),
                estimate: CostEstimate {
                    units: 0,
                    unit_name: "offline".into(),
                },
            },
        )
        .unwrap()
        .review_digest();
    ledger.approve("preview", &digest).unwrap();
    ledger.begin_submission("preview", request).unwrap();
    let mut ledger: ProviderJobLedger =
        serde_json::from_value(serde_json::to_value(ledger).unwrap()).unwrap();
    assert!(ledger.begin_submission("preview", request).is_err());
    ledger.record_task("preview", "cached-task").unwrap();
    ledger
        .record_status("preview", "cached-task", ProviderStatus::OutputAvailable)
        .unwrap();
    assert!(
        PersonaWizard::attach_provider(
            &fixture.wizard,
            0,
            Stage::Preview,
            &fixture.photo,
            &ledger,
            "preview",
        )
        .is_err()
    );
    ledger
        .record_download("preview", "cached-task", ArtifactFormat::Png, PHOTO)
        .unwrap();
    assert!(
        PersonaWizard::attach_provider(
            &fixture.wizard,
            0,
            Stage::Body,
            &fixture.source,
            &ledger,
            "preview",
        )
        .is_err()
    );
    let another = fixture.folder.join("Alt.png");
    fs::write(&another, b"\x89PNG\r\n\x1a\nother-photo").unwrap();
    assert!(matches!(
        PersonaWizard::attach_provider(
            &fixture.wizard,
            0,
            Stage::Preview,
            &another,
            &ledger,
            "preview",
        ),
        Err(WizardError::Receipt)
    ));
    let attached = PersonaWizard::attach_provider(
        &fixture.wizard,
        0,
        Stage::Preview,
        &fixture.photo,
        &ledger,
        "preview",
    )
    .unwrap();
    let receipt = attached.stages[&Stage::Preview]
        .provider_receipt
        .as_ref()
        .unwrap();
    assert_eq!(receipt.task, "cached-task");
    assert_eq!(receipt.request_digest, digest);
    assert_eq!(attached.pending_inputs(), [Stage::Preview, Stage::Body]);
    let other_path = fixture.folder.join("Other.wizard.json");
    PersonaWizard::create(&other_path, "Local cast").unwrap();
    assert!(matches!(
        PersonaWizard::attach_provider(
            &other_path,
            0,
            Stage::Preview,
            &fixture.photo,
            &ledger,
            "preview",
        ),
        Err(WizardError::Receipt)
    ));
}
