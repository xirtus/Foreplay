// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::{
    provider_http::tests::{add_reference, loopback, response},
    wizard::Stage,
};
use serde_json::json;

use super::*;

struct Fixture {
    _folder: tempfile::TempDir,
    wizard: PathBuf,
    request: PathBuf,
    output: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let folder = tempfile::tempdir().unwrap();
        let wizard = folder.path().join("Hero.wizard.json");
        let request = folder.path().join("reference.json");
        let output = folder.path().join("Front.png");
        PersonaWizard::create(&wizard, "Hero").unwrap();
        fs::write(&request, br#"{"model":"gemini-3.1-flash-image","prompt":"Neutral front-facing adult character study"}"#).unwrap();
        Self {
            _folder: folder,
            wizard,
            request,
            output,
        }
    }

    fn jobs(&self) -> NanoBananaJobs {
        NanoBananaJobs::open(&self.wizard).unwrap()
    }

    fn approve(&self, job: &str) {
        let jobs = self.jobs();
        let plan = jobs.plan(job, &self.request, 8).unwrap();
        assert_eq!(plan.model.as_deref(), Some("gemini-3.1-flash-image"));
        jobs.approve(job, &plan.review_digest).unwrap();
    }
}

fn png() -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    image::DynamicImage::new_rgb8(2, 2)
        .write_to(&mut bytes, image::ImageFormat::Png)
        .unwrap();
    bytes.into_inner()
}

#[test]
fn nano_sends_only_selected_reviewed_local_references_after_approval() {
    let fixture = Fixture::new();
    let (_, front) = add_reference(&fixture.wizard, Stage::Front, "InputFront.png", 5);
    let (_, profile) = add_reference(&fixture.wizard, Stage::Profile, "InputSide.jpg", 11);
    fs::write(&fixture.request, br#"{"model":"gemini-3.1-flash-image","prompt":"Make a neutral clay study","reference_views":["front","right"]}"#).unwrap();
    let jobs = fixture.jobs();
    let plan = jobs.plan("image-preview", &fixture.request, 8).unwrap();
    assert_eq!(plan.references.len(), 2);
    assert_eq!(plan.references[0].sha256, digest(&front));
    let (agent, root, server) = loopback(|_| {
        vec![Box::new(move |headers, body, stream| {
            assert!(
                headers.starts_with("post /v1beta/models/gemini-3.1-flash-image:generatecontent ")
            );
            assert_eq!(
                serde_json::from_slice::<Value>(body).unwrap(),
                json!({
                    "contents":[{"role":"user","parts":[
                        {"text":"Reference view: front."},
                        {"inlineData":{"mimeType":"image/png","data":STANDARD.encode(front)}},
                        {"text":"Reference view: right."},
                        {"inlineData":{"mimeType":"image/jpeg","data":STANDARD.encode(profile)}},
                        {"text":"Make a neutral clay study"}
                    ]}],
                    "generationConfig":{"responseModalities":["IMAGE"]}
                })
            );
            let result = json!({"responseId":"nano-preview","candidates":[{"content":{"parts":[
                {"inlineData":{"mimeType":"image/png","data":STANDARD.encode(png())}}
            ]}}]});
            response(stream, "200 OK", "", &serde_json::to_vec(&result).unwrap());
        })]
    });
    let client = NanoBananaClient {
        api: format!("{root}/v1beta"),
        agent,
        key: "fixture-key".into(),
    };
    assert!(matches!(
        jobs.submit(&client, "image-preview", &fixture.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    jobs.approve("image-preview", &plan.review_digest).unwrap();
    let result = jobs
        .submit(&client, "image-preview", &fixture.request)
        .unwrap();
    assert!(matches!(
        result.state,
        ProviderJobState::ResponseReady { .. }
    ));
    assert!(matches!(
        fixture
            .jobs()
            .submit(&client, "image-preview", &fixture.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    let ledger = fs::read_to_string(result.ledger).unwrap();
    assert!(!ledger.contains("InputFront"));
    assert!(!ledger.contains("inlineData"));
    fixture
        .jobs()
        .export("image-preview", &fixture.output)
        .unwrap();
    assert_eq!(fs::read(&fixture.output).unwrap(), png());
    server.join().unwrap();
}

#[test]
fn approved_response_is_recovered_locally_and_attached_to_front_reference() {
    let fixture = Fixture::new();
    fixture.approve("front");
    let jobs = fixture.jobs();
    let ledger_path = jobs.files.ledger.clone();
    let saved_intent = ledger_path.with_extension("test-intent.json");
    let intent = saved_intent.clone();
    let (agent, root, server) = loopback(|_| {
        vec![Box::new(move |headers, body, stream| {
            assert!(
                headers.starts_with("post /v1beta/models/gemini-3.1-flash-image:generatecontent ")
            );
            assert!(headers.contains("x-goog-api-key: fixture-key"));
            assert!(!headers.contains("authorization:"));
            assert_eq!(
                serde_json::from_slice::<Value>(body).unwrap(),
                json!({
                    "contents":[{"role":"user","parts":[{"text":"Neutral front-facing adult character study"}]}],
                    "generationConfig":{"responseModalities":["IMAGE"]}
                })
            );
            let persisted = fs::read(ledger_path).unwrap();
            let led: ProviderJobLedger = serde_json::from_slice(&persisted).unwrap();
            assert_eq!(
                led.get("front").unwrap().state(),
                &ProviderJobState::Submitting
            );
            fs::write(intent, persisted).unwrap();
            let good_image = STANDARD.encode(png());
            let result = json!({"responseId":"google-response-1","candidates":[{"content":{"parts":[
                {"thought":true,"inlineData":{"mimeType":"image/png","data":"thought-not-raster"}},
                {"inlineData":{"mimeType":"image/png","data":good_image}}
            ]}}]});
            response(stream, "200 OK", "", &serde_json::to_vec(&result).unwrap());
        })]
    });
    let client = NanoBananaClient {
        api: format!("{root}/v1beta"),
        agent,
        key: "fixture-key".into(),
    };
    let changed_request = fixture.request.with_file_name("changed.json");
    fs::write(
        &changed_request,
        br#"{"model":"gemini-3-pro-image","prompt":"Neutral front-facing adult character study"}"#,
    )
    .unwrap();
    assert!(matches!(
        jobs.submit(&client, "front", &changed_request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::ApprovalMismatch
        ))
    ));
    let result = jobs.submit(&client, "front", &fixture.request).unwrap();
    let ProviderJobState::ResponseReady {
        response: Some(response_id),
        ..
    } = result.state
    else {
        panic!("expected a synchronous receipt");
    };
    assert_eq!(response_id, "google-response-1");
    server.join().unwrap();

    // Simulate losing the ledger write after the atomic response-cache write.
    fs::copy(saved_intent, &result.ledger).unwrap();
    let recovered = fixture.jobs().recover("front").unwrap();
    assert!(matches!(
        recovered.state,
        ProviderJobState::ResponseReady { .. }
    ));
    fs::write(&fixture.output, b"existing local image").unwrap();
    assert!(matches!(
        fixture.jobs().export("front", &fixture.output),
        Err(ProviderHttpError::ImageOutput)
    ));
    assert_eq!(fs::read(&fixture.output).unwrap(), b"existing local image");
    fs::remove_file(&fixture.output).unwrap();

    fixture.jobs().export("front", &fixture.output).unwrap();
    assert_eq!(fs::read(&fixture.output).unwrap(), png());
    fixture.jobs().export("front", &fixture.output).unwrap();
    let ledger_text = fs::read_to_string(recovered.ledger).unwrap();
    assert!(!ledger_text.contains("fixture-key"));
    assert!(!ledger_text.contains("character study"));
    let ledger = serde_json::from_str(&ledger_text).unwrap();
    let wizard = PersonaWizard::attach_provider(
        &fixture.wizard,
        0,
        Stage::Front,
        &fixture.output,
        &ledger,
        "front",
    )
    .unwrap();
    let receipt = wizard.stages[&Stage::Front]
        .provider_receipt
        .as_ref()
        .unwrap();
    assert_eq!(receipt.response_id.as_deref(), Some("google-response-1"));
    assert!(receipt.task.is_empty());
    assert_eq!(receipt.provider, Provider::NanoBanana);
}

#[test]
fn definite_rejection_can_retry_but_ambiguous_delivery_blocks_a_duplicate() {
    let fixture = Fixture::new();
    fixture.approve("front");
    fixture.approve("duplicate");
    let (agent, root, server) = loopback(|_| {
        vec![
            Box::new(|_, _, stream| {
                response(stream, "429 Too Many Requests", "Retry-After: 2\r\n", b"{}")
            }),
            Box::new(|headers, _, _| assert!(headers.starts_with("post /v1beta/models/"))),
        ]
    });
    let client = NanoBananaClient {
        api: format!("{root}/v1beta"),
        agent,
        key: "fixture-key".into(),
    };
    let jobs = fixture.jobs();
    assert!(matches!(
        jobs.submit(&client, "front", &fixture.request),
        Err(ProviderHttpError::Response { status: 429, .. })
    ));
    assert_eq!(
        jobs.status("front").unwrap().state,
        ProviderJobState::Approved
    );
    assert!(matches!(
        jobs.submit(&client, "front", &fixture.request),
        Err(ProviderHttpError::Transport)
    ));
    assert_eq!(
        fixture.jobs().status("front").unwrap().state,
        ProviderJobState::Submitting
    );
    assert!(matches!(
        fixture.jobs().recover("front"),
        Err(ProviderHttpError::NoImageResponse)
    ));
    assert!(matches!(
        fixture
            .jobs()
            .submit(&client, "duplicate", &fixture.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::UnresolvedDuplicate
        ))
    ));
    server.join().unwrap();
}

#[test]
fn revoked_capability_blocks_nano_banana_network_and_cached_recovery() {
    let fixture = Fixture::new();
    fixture.approve("front");
    let jobs = fixture.jobs();
    assert_eq!(
        jobs.capability("front").unwrap().unwrap().state,
        ProviderCapabilityState::Granted
    );
    jobs.revoke_capability("front").unwrap();

    // A revoked capability stops the paid network submission before transport.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let root = format!("http://{}", listener.local_addr().unwrap());
    let client = NanoBananaClient {
        api: format!("{root}/v1beta"),
        agent: ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .http_status_as_error(false)
            .timeout_global(Some(std::time::Duration::from_secs(1)))
            .build()
            .into(),
        key: "fixture-key".into(),
    };
    assert!(matches!(
        jobs.submit(&client, "front", &fixture.request),
        Err(ProviderHttpError::CapabilityRevoked)
    ));
    assert!(matches!(
        listener.accept(),
        Err(ref error) if error.kind() == std::io::ErrorKind::WouldBlock
    ));
    assert!(matches!(
        jobs.status("front").unwrap().state,
        ProviderJobState::Approved
    ));

    // Simulate a ledger that reached Submitting before the crash: recovery of
    // the cached response is also blocked by the persisted revocation.
    let request = PreparedRequest::read(&fs::read(&fixture.request).unwrap(), &jobs.files).unwrap();
    let mut store = jobs.files.lock().unwrap();
    store
        .ledger
        .begin_submission("front", &request.review_payload().unwrap())
        .unwrap();
    store.save().unwrap();
    drop(store);
    assert!(matches!(
        jobs.recover("front"),
        Err(ProviderHttpError::CapabilityRevoked)
    ));
}
