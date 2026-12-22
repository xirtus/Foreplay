use foreplay_persona::provider_jobs::{
    ArtifactFormat, CostEstimate, Operation, Provider, ProviderJobError, ProviderJobLedger,
    ProviderJobState, ProviderRequest, ProviderStatus,
};
use sha2::{Digest, Sha256};

fn request(provider: Provider, operation: Operation, payload: &[u8]) -> ProviderRequest {
    ProviderRequest {
        provider,
        operation,
        project: "persona-cast".into(),
        payload_digest: format!("{:x}", Sha256::digest(payload)),
        estimate: CostEstimate {
            units: 20,
            unit_name: "credits".into(),
        },
    }
}

#[test]
fn lost_provider_receipt_requires_reconciliation_before_any_retry() {
    let payload = b"rig this approved model";
    let mut ledger = ProviderJobLedger::default();
    let request = request(Provider::Tripo, Operation::Rig, payload);
    let reviewed = ledger
        .draft("job", request.clone())
        .unwrap()
        .review_digest();
    assert_eq!(
        ledger.begin_submission("job", payload),
        Err(ProviderJobError::InvalidTransition)
    );
    assert_eq!(
        ledger.approve("job", "other approval"),
        Err(ProviderJobError::ApprovalMismatch)
    );
    ledger.approve("job", &reviewed).unwrap();
    assert_eq!(
        ledger.begin_submission("job", b"changed model"),
        Err(ProviderJobError::ApprovalMismatch)
    );
    ledger.begin_submission("job", payload).unwrap();

    let snapshot = serde_json::to_string(&ledger).unwrap();
    assert!(!snapshot.contains("rig this approved model"));
    let mut reopened: ProviderJobLedger = serde_json::from_str(&snapshot).unwrap();
    assert_eq!(
        reopened.draft("job", request.clone()).unwrap().state(),
        &ProviderJobState::Submitting
    );
    assert_eq!(
        reopened.begin_submission("job", payload),
        Err(ProviderJobError::InvalidTransition)
    );
    let review_again = reopened
        .draft("new-local-id", request.clone())
        .unwrap()
        .review_digest();
    reopened.approve("new-local-id", &review_again).unwrap();
    assert_eq!(
        reopened.begin_submission("new-local-id", payload),
        Err(ProviderJobError::UnresolvedDuplicate)
    );
    let different_quote = ProviderRequest {
        estimate: CostEstimate {
            units: 40,
            unit_name: "credits".into(),
        },
        ..request
    };
    assert_eq!(
        reopened.draft("job", different_quote),
        Err(ProviderJobError::ConflictingJobId)
    );

    reopened
        .record_task("job", "original remote receipt")
        .unwrap();
    reopened
        .record_task("job", "original remote receipt")
        .unwrap();
    assert_eq!(
        reopened.record_task("job", "duplicate remote receipt"),
        Err(ProviderJobError::InvalidTransition)
    );
    reopened
        .record_status("job", "original remote receipt", ProviderStatus::InProgress)
        .unwrap();
    assert_eq!(
        reopened.get("job").unwrap().state(),
        &ProviderJobState::InProgress {
            task: "original remote receipt".into()
        }
    );
}

#[test]
fn downloaded_reference_stays_bound_to_the_approved_job_and_result() {
    let payload = b"reference sheet prompt";
    let mut ledger = ProviderJobLedger::default();
    let request = request(Provider::NanoBanana, Operation::ImagePreview, payload);
    let reviewed = ledger.draft("preview", request).unwrap().review_digest();
    ledger.approve("preview", &reviewed).unwrap();
    ledger.begin_submission("preview", payload).unwrap();
    ledger.record_task("preview", "preview result").unwrap();
    assert_eq!(
        ledger.record_status("preview", "wrong result", ProviderStatus::OutputAvailable),
        Err(ProviderJobError::InvalidTransition)
    );
    ledger
        .record_status("preview", "preview result", ProviderStatus::OutputAvailable)
        .unwrap();
    assert_eq!(
        ledger.record_download("preview", "preview result", ArtifactFormat::Glb, b"glTF"),
        Err(ProviderJobError::ArtifactMismatch)
    );

    let png = b"\x89PNG\r\n\x1a\nreference";
    let receipt = ledger
        .record_download("preview", "preview result", ArtifactFormat::Png, png)
        .unwrap();
    receipt.verify(png).unwrap();
    assert_eq!(
        receipt.verify(b"changed result"),
        Err(ProviderJobError::ArtifactMismatch)
    );
    assert!(matches!(
        ledger.get("preview").unwrap().state(),
        ProviderJobState::Ready { .. }
    ));
    assert_eq!(
        ledger.record_status("preview", "preview result", ProviderStatus::Failed),
        Err(ProviderJobError::InvalidTransition)
    );
}
