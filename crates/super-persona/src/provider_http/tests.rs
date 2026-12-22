// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::{
    io::{BufRead, BufReader},
    net::{TcpListener, TcpStream},
    process::Command,
    thread,
    time::Instant,
};

use serde_json::json;

use super::*;
use crate::{
    CharacterSourceOrigin, CharacterSourceProvenance,
    wizard::{Review, Stage},
};

struct TestProject {
    folder: tempfile::TempDir,
    wizard_path: PathBuf,
    request: PathBuf,
}

impl TestProject {
    fn new() -> Self {
        let folder = tempfile::tempdir().unwrap();
        let wizard_path = folder.path().join("Cast.wizard.json");
        let request = folder.path().join("request.json");
        PersonaWizard::create(&wizard_path, "Cast").unwrap();
        fs::write(
            &request,
            br#"{"ai_model":"meshy-7.5","should_texture":true,"texture_model":"meshy-7","prompt":"An original character in a canvas jacket"}"#,
        ).unwrap();
        Self {
            folder,
            wizard_path,
            request,
        }
    }

    fn jobs(&self) -> ProviderJobs {
        ProviderJobs::open(&self.wizard_path, Generator::Meshy).unwrap()
    }

    fn approve(&self, id: &str) {
        let jobs = self.jobs();
        let request = jobs.plan(id, &self.request, 30).unwrap();
        jobs.approve(id, &request.review_digest).unwrap();
    }
}

pub(super) type Handler = Box<dyn FnOnce(&str, &[u8], TcpStream) + Send>;

fn mock(
    generator: Generator,
    build: impl FnOnce(&str) -> Vec<Handler>,
) -> (ProviderClient, thread::JoinHandle<()>) {
    let (agent, root, worker) = loopback(build);
    let mut client = ProviderClient::new(generator, "fixture-key").unwrap();
    client.api = match generator {
        Generator::Meshy => format!("{root}/openapi/v2"),
        Generator::Tripo => format!("{root}/v3"),
    };
    client.assets = vec![format!("{root}/assets/")];
    client.agent = agent;
    (client, worker)
}

pub(super) fn loopback(
    build: impl FnOnce(&str) -> Vec<Handler>,
) -> (Agent, String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let root = format!("http://{}", listener.local_addr().unwrap());
    let handlers = build(&root);
    let agent = Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(4)))
        .build()
        .into();
    let worker = thread::spawn(move || {
        for handler in handlers {
            let deadline = Instant::now() + Duration::from_secs(4);
            let sock = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error)
                        if error.kind() == io::ErrorKind::WouldBlock
                            && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("missing expected request: {error}"),
                }
            };
            sock.set_nonblocking(false).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(4))).unwrap();
            let mut input = BufReader::new(sock);
            let mut headers = String::new();
            loop {
                let mut header = String::new();
                assert!(input.read_line(&mut header).unwrap() > 0);
                if header == "\r\n" {
                    break;
                }
                headers.push_str(&header.to_ascii_lowercase());
            }
            let len = headers
                .lines()
                .find_map(|line| {
                    line.strip_prefix("content-length: ")?
                        .trim()
                        .parse::<usize>()
                        .ok()
                })
                .unwrap_or(0);
            let mut body = vec![0; len];
            input.read_exact(&mut body).unwrap();
            handler(&headers, &body, input.into_inner());
        }
    });
    (agent, root, worker)
}

pub(super) fn response(mut stream: TcpStream, status: &str, headers: &str, bytes: &[u8]) {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n",
        bytes.len()
    )
    .unwrap();
    stream.write_all(bytes).unwrap();
}

fn task(status: &str, input: Value, output: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({ "id":"task-a", "type":"text-to-3d", "status":status, "input":input, "output":output })).unwrap()
}

fn glb() -> Vec<u8> {
    let json = br#"{"asset":{"version":"2.0"}} "#;
    assert_eq!(json.len() % 4, 0);
    let mut bytes = b"glTF\x02\x00\x00\x00".to_vec();
    bytes.extend_from_slice(&((20 + json.len()) as u32).to_le_bytes());
    bytes.extend_from_slice(&(json.len() as u32).to_le_bytes());
    bytes.extend_from_slice(b"JSON");
    bytes.extend_from_slice(json);
    bytes
}

pub(super) fn add_reference(
    wizard_path: &Path,
    stage: Stage,
    filename: &str,
    color: u8,
) -> (PathBuf, Vec<u8>) {
    let image = wizard_path.with_file_name(filename);
    image::RgbImage::from_pixel(40, 40, image::Rgb([color, 2, 3]))
        .save(&image)
        .unwrap();
    let wizard = PersonaWizard::open(wizard_path).unwrap();
    let candidate = PersonaWizard::record_local(
        wizard_path,
        wizard.revision,
        stage,
        &image,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Local,
            label: "Generated test swatch".into(),
        },
    )
    .unwrap();
    PersonaWizard::review(wizard_path, candidate.revision, stage, Review::Approved).unwrap();
    let bytes = fs::read(&image).unwrap();
    (image, bytes)
}

#[test]
fn meshy_references_bind_the_exact_reviewed_order_and_retry_without_public_urls() {
    use base64::{Engine, engine::general_purpose::STANDARD};

    let project = TestProject::new();
    fs::write(&project.request, br#"{"ai_model":"meshy-7.5","should_texture":true,"texture_model":"meshy-7","reference_views":["front","right"]}"#).unwrap();
    let jobs = project.jobs();
    assert!(matches!(
        jobs.plan("views", &project.request, 30),
        Err(ProviderHttpError::Wizard(WizardError::Missing(
            Stage::Front
        )))
    ));
    let (front_file, front) =
        add_reference(&project.wizard_path, Stage::Front, "private-front.png", 1);
    let (_, profile) = add_reference(
        &project.wizard_path,
        Stage::Profile,
        "private-profile.jpg",
        7,
    );
    let plan = jobs.plan("views", &project.request, 30).unwrap();
    assert_eq!(plan.request.operation, Operation::GenerateFromReferences);
    assert_eq!(plan.references[0].sha256, digest(&front));
    assert_eq!(plan.references[1].sha256, digest(&profile));
    let expected = json!({
        "ai_model":"meshy-7.5", "should_texture":true, "texture_model":"meshy-7",
        "image_urls":[format!("data:image/png;base64,{}", STANDARD.encode(&front)),
                      format!("data:image/jpeg;base64,{}", STANDARD.encode(&profile))],
        "target_formats":["glb"]
    });
    let (client, worker) = mock(Generator::Meshy, |_| {
        let repeated = expected.clone();
        let waiting = json!({"id":"mesh-views","type":"multi-image-to-3d","status":"PENDING"});
        vec![
            Box::new(move |headers, body, stream| {
                assert!(headers.starts_with("post /openapi/v2/multi-image-to-3d "));
                assert_eq!(serde_json::from_slice::<Value>(body).unwrap(), expected);
                response(stream, "429 Too Many Requests", "Retry-After: 3\r\n", b"{}");
            }),
            Box::new(move |_, body, stream| {
                assert_eq!(serde_json::from_slice::<Value>(body).unwrap(), repeated);
                response(
                    stream,
                    "202 Accepted",
                    "",
                    &serde_json::to_vec(&waiting).unwrap(),
                );
            }),
        ]
    });
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    jobs.approve("views", &plan.review_digest).unwrap();
    let wizard = PersonaWizard::open(&project.wizard_path).unwrap();
    let wizard = PersonaWizard::review(
        &project.wizard_path,
        wizard.revision,
        Stage::Profile,
        Review::ChangesRequested,
    )
    .unwrap();
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Wizard(WizardError::ReviewRequired(_)))
    ));
    PersonaWizard::review(
        &project.wizard_path,
        wizard.revision,
        Stage::Profile,
        Review::Approved,
    )
    .unwrap();
    fs::write(&front_file, &profile).unwrap();
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Wizard(WizardError::Changed(
            Stage::Front
        )))
    ));
    fs::write(&front_file, &front).unwrap();
    let changed = project.request.with_file_name("flipped.json");
    let mut request: Value = serde_json::from_slice(&fs::read(&project.request).unwrap()).unwrap();
    request["reference_views"][1] = json!("left");
    fs::write(&changed, serde_json::to_vec(&request).unwrap()).unwrap();
    assert!(matches!(
        jobs.submit(&client, "views", &changed),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::ApprovalMismatch
        ))
    ));
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Response {
            status: 429,
            retry_after_seconds: 3
        })
    ));
    assert_eq!(
        project.jobs().status("views").unwrap().state,
        ProviderJobState::Approved
    );
    let receipt = project
        .jobs()
        .submit(&client, "views", &project.request)
        .unwrap();
    assert_eq!(
        receipt.state,
        ProviderJobState::InProgress {
            task: "mesh-views".into()
        }
    );
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    let ledger = fs::read_to_string(receipt.ledger).unwrap();
    assert!(!ledger.contains("data:image"));
    assert!(!ledger.contains("private-"));
    worker.join().unwrap();
}

#[test]
fn tripo_uploads_approved_bytes_then_recovers_the_same_multiview_job() {
    let project = TestProject::new();
    let (_, front) = add_reference(&project.wizard_path, Stage::Front, "local-front.png", 4);
    let (_, profile) = add_reference(&project.wizard_path, Stage::Profile, "local-side.jpg", 6);
    fs::write(&project.request, br#"{"model":"v3.1-20260211","texture":true,"pbr":true,"reference_views":["front","left"]}"#).unwrap();
    let jobs = ProviderJobs::open(&project.wizard_path, Generator::Tripo).unwrap();
    let plan = jobs.plan("views", &project.request, 30).unwrap();
    assert_eq!(plan.references[1].sha256, digest(&profile));
    let external_id = plan.external_task_id.unwrap();
    let verify_upload = |name: &'static str,
                         mime: &'static str,
                         image: Vec<u8>,
                         success: bool,
                         token: &'static str|
     -> Handler {
        Box::new(move |headers, body, stream| {
            assert!(headers.starts_with("post /v3/files "));
            let boundary = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-type: multipart/form-data; boundary="))
                .unwrap()
                .trim();
            let prefix = format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\nContent-Type: {mime}\r\n\r\n"
            );
            let suffix = format!("\r\n--{boundary}--\r\n");
            assert_eq!(
                body.strip_prefix(prefix.as_bytes())
                    .unwrap()
                    .strip_suffix(suffix.as_bytes())
                    .unwrap(),
                image
            );
            if success {
                response(
                    stream,
                    "200 OK",
                    "",
                    &serde_json::to_vec(&json!({"code":0, "data":{"file_token":token}})).unwrap(),
                );
            } else {
                response(stream, "429 Too Many Requests", "Retry-After: 2\r\n", b"{}");
            }
        })
    };
    let (client, worker) = mock(Generator::Tripo, |_| {
        let wrong = json!({"code":0,"data":{"task_id":"tripo-views","type":"multiview_to_model","status":"running","external_task_id":"wrong"}});
        let correct = json!({"code":0,"data":{"task_id":"tripo-views","type":"multiview_to_model","status":"running","external_task_id":external_id}});
        vec![
            verify_upload("front.png", "image/png", front.clone(), false, ""),
            verify_upload("front.png", "image/png", front, true, "fixture-front-token"),
            verify_upload(
                "left.jpg",
                "image/jpeg",
                profile,
                true,
                "fixture-side-token",
            ),
            Box::new(move |headers, body, _stream| {
                assert!(headers.starts_with("post /v3/generation/multiview-to-model "));
                assert_eq!(
                    serde_json::from_slice::<Value>(body).unwrap(),
                    json!({
                        "model":"v3.1-20260211","texture":true,"pbr":true,
                        "external_task_id":external_id, "inputs":[{"front":"fixture-front-token"},{"left":"fixture-side-token"}]
                    })
                );
            }),
            Box::new(move |headers, _, stream| {
                assert!(headers.starts_with("get /v3/tasks/tripo-views "));
                response(stream, "200 OK", "", &serde_json::to_vec(&wrong).unwrap());
            }),
            Box::new(move |_, _, stream| {
                response(stream, "200 OK", "", &serde_json::to_vec(&correct).unwrap())
            }),
        ]
    });
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    jobs.approve("views", &plan.review_digest).unwrap();
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Response {
            status: 429,
            retry_after_seconds: 2
        })
    ));
    assert_eq!(
        jobs.status("views").unwrap().state,
        ProviderJobState::Approved
    );
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Transport)
    ));
    let jobs = ProviderJobs::open(&project.wizard_path, Generator::Tripo).unwrap();
    assert_eq!(
        jobs.status("views").unwrap().state,
        ProviderJobState::Submitting
    );
    assert!(matches!(
        jobs.submit(&client, "views", &project.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    assert!(matches!(
        jobs.recover(&client, "views", &project.request, "tripo-views"),
        Err(ProviderHttpError::RecoveryMismatch)
    ));
    let receipt = jobs
        .recover(&client, "views", &project.request, "tripo-views")
        .unwrap();
    assert_eq!(
        receipt.state,
        ProviderJobState::InProgress {
            task: "tripo-views".into()
        }
    );
    let ledger = fs::read_to_string(receipt.ledger).unwrap();
    assert!(!ledger.contains("fixture-front-token"));
    assert!(!ledger.contains("local-side"));
    worker.join().unwrap();
}

#[test]
fn approves_submits_resumes_downloads_and_attaches() {
    let project = TestProject::new();
    let jobs = project.jobs();
    let durable_ledger = jobs.files.ledger.clone();
    let (client, server) = mock(Generator::Meshy, |root| {
        let output = json!({"model_urls":{"glb": format!("{root}/assets/model.glb?sig=fixture") }});
        let success = task("SUCCEEDED", Value::Null, output);
        let successful_poll = success.clone();
        vec![
            Box::new(move |headers, body, stream| {
                assert!(headers.starts_with("post /openapi/v2/text-to-3d "));
                assert!(headers.contains("authorization: bearer fixture-key"));
                let persisted: ProviderJobLedger =
                    serde_json::from_slice(&fs::read(durable_ledger).unwrap()).unwrap();
                assert_eq!(
                    *persisted.get("body").unwrap().state(),
                    ProviderJobState::Submitting
                );
                assert_eq!(
                    serde_json::from_slice::<Value>(body).unwrap(),
                    json!({
                        "prompt":"An original character in a canvas jacket",
                        "ai_model":"meshy-7.5", "should_texture":true,
                        "texture_model":"meshy-7", "target_formats":["glb"]
                    })
                );
                response(
                    stream,
                    "202 Accepted",
                    "Retry-After: 8\r\n",
                    &task("PENDING", Value::Null, Value::Null),
                );
            }),
            Box::new(|headers, _, stream| {
                assert!(headers.starts_with("get /openapi/v2/tasks/task-a "));
                assert!(headers.contains("authorization: bearer fixture-key"));
                response(
                    stream,
                    "429 Too Many Requests",
                    "Retry-After: 42\r\n",
                    b"{}",
                );
            }),
            Box::new(move |headers, _, stream| {
                assert!(headers.starts_with("get /openapi/v2/tasks/task-a "));
                response(stream, "200 OK", "", &successful_poll);
            }),
            Box::new(move |headers, _, stream| {
                assert!(headers.starts_with("get /openapi/v2/tasks/task-a "));
                response(stream, "200 OK", "", &success);
            }),
            Box::new(|headers, _, stream| {
                assert!(headers.starts_with("get /assets/model.glb?sig=fixture "));
                assert!(!headers.contains("authorization:"));
                response(stream, "200 OK", "", &glb());
            }),
        ]
    });
    let plan = jobs.plan("body", &project.request, 30).unwrap();
    assert_eq!(plan.state, ProviderJobState::Draft);
    assert!(matches!(
        jobs.approve("body", "bad-review"),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::ApprovalMismatch
        ))
    ));
    assert!(matches!(
        jobs.submit(&client, "body", &project.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    jobs.approve("body", &plan.review_digest).unwrap();
    let changed_request = project.folder.path().join("changed.json");
    fs::write(
        &changed_request,
        br#"{"ai_model":"meshy-7.5","should_texture":false,"prompt":"Another character"}"#,
    )
    .unwrap();
    assert!(matches!(
        jobs.submit(&client, "body", &changed_request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::ApprovalMismatch
        ))
    ));
    assert_eq!(
        jobs.submit(&client, "body", &project.request)
            .unwrap()
            .retry_after_seconds,
        Some(8)
    );

    let jobs = project.jobs();
    assert!(matches!(
        jobs.submit(&client, "body", &project.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    assert!(matches!(
        jobs.poll(&client, "body"),
        Err(ProviderHttpError::Response {
            status: 429,
            retry_after_seconds: 42
        })
    ));
    assert!(matches!(
        jobs.status("body").unwrap().state,
        ProviderJobState::InProgress { .. }
    ));
    assert!(matches!(
        jobs.poll(&client, "body").unwrap().state,
        ProviderJobState::OutputAvailable { .. }
    ));
    let asset = project.folder.path().join("Body.glb");
    // Simulate the previous process saving the file and exiting before it saved the ready ledger.
    fs::write(&asset, glb()).unwrap();
    let ready = project.jobs().download(&client, "body", &asset).unwrap();
    assert!(matches!(ready.state, ProviderJobState::Ready { .. }));
    assert_eq!(
        project
            .jobs()
            .download(&client, "body", &asset)
            .unwrap()
            .state,
        ready.state
    );
    server.join().unwrap();
    let ledger_bytes = fs::read_to_string(ready.ledger).unwrap();
    assert!(!ledger_bytes.contains("fixture-key"));
    assert!(!ledger_bytes.contains("sig=fixture"));
    assert!(!ledger_bytes.contains("canvas jacket"));
    let ledger = serde_json::from_str(&ledger_bytes).unwrap();
    let wizard = PersonaWizard::attach_provider(
        &project.wizard_path,
        0,
        crate::wizard::Stage::Body,
        &asset,
        &ledger,
        "body",
    )
    .unwrap();
    let receipt = wizard.stages[&crate::wizard::Stage::Body]
        .provider_receipt
        .as_ref()
        .unwrap();
    assert_eq!(receipt.task, "task-a");
    assert_eq!(receipt.request_digest, ready.review_digest);
}

#[test]
fn ambiguous_submission_blocks_duplicates_until_matching_task_is_recovered() {
    let project = TestProject::new();
    let payload: Value = serde_json::from_slice(
        &project
            .jobs()
            .payload_request(&fs::read(&project.request).unwrap())
            .unwrap()
            .payload,
    )
    .unwrap();
    project.approve("photo-fit");
    project.approve("duplicate");
    let mut wrong_input = payload.clone();
    wrong_input["prompt"] = json!("Unrelated request");
    let (client, server) = mock(Generator::Meshy, |_| {
        vec![
            Box::new(|headers, _, _| {
                assert!(headers.starts_with("post /openapi/v2/text-to-3d "));
                // The server received the submission, but the client never got a receipt.
            }),
            Box::new(move |_, _, stream| {
                response(
                    stream,
                    "200 OK",
                    "",
                    &task("IN_PROGRESS", wrong_input, Value::Null),
                )
            }),
            Box::new(move |_, _, stream| {
                response(
                    stream,
                    "200 OK",
                    "Retry-After: 6\r\n",
                    &task("IN_PROGRESS", payload, Value::Null),
                )
            }),
        ]
    });
    assert!(matches!(
        project
            .jobs()
            .submit(&client, "photo-fit", &project.request),
        Err(ProviderHttpError::Transport)
    ));
    assert_eq!(
        project.jobs().status("photo-fit").unwrap().state,
        ProviderJobState::Submitting
    );
    assert!(matches!(
        project
            .jobs()
            .submit(&client, "duplicate", &project.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::UnresolvedDuplicate
        ))
    ));
    assert!(matches!(
        project
            .jobs()
            .recover(&client, "photo-fit", &project.request, "task-a"),
        Err(ProviderHttpError::RecoveryMismatch)
    ));
    let recovered = project
        .jobs()
        .recover(&client, "photo-fit", &project.request, "task-a")
        .unwrap();
    assert_eq!(
        recovered.state,
        ProviderJobState::InProgress {
            task: "task-a".into()
        }
    );
    assert_eq!(recovered.retry_after_seconds, Some(6));
    server.join().unwrap();
}

#[test]
fn rejects_untrusted_origins_and_redirected_downloads() {
    let (client, server) = mock(Generator::Meshy, |_| {
        vec![Box::new(|headers, _, stream| {
            assert!(headers.starts_with("get /assets/start.glb "));
            response(stream, "302 Found", "Location: /unexpected.glb\r\n", b"");
        })]
    });
    assert!(matches!(
        client.download_glb("http://127.0.0.2/model.glb"),
        Err(ProviderHttpError::AssetHost)
    ));
    assert!(matches!(
        client.download_glb(&format!("{}start.glb", client.assets[0])),
        Err(ProviderHttpError::Response { status: 302, .. })
    ));
    server.join().unwrap();
}

#[test]
fn permits_retry_for_confirmed_rejection_and_preserves_existing_asset() {
    let project = TestProject::new();
    project.approve("body");
    let (client, server) = mock(Generator::Meshy, |root| {
        let output = json!({"model_urls":{"glb": format!("{root}/assets/model.glb") }});
        let success = task("SUCCEEDED", Value::Null, output);
        let successful_poll = success.clone();
        vec![
            Box::new(|_, _, stream| {
                response(stream, "429 Too Many Requests", "Retry-After: 4\r\n", b"{}")
            }),
            Box::new(|_, _, stream| {
                response(
                    stream,
                    "202 Accepted",
                    "",
                    &task("PENDING", Value::Null, Value::Null),
                )
            }),
            Box::new(move |_, _, stream| response(stream, "200 OK", "", &successful_poll)),
            Box::new(move |_, _, stream| response(stream, "200 OK", "", &success)),
            Box::new(|_, _, stream| response(stream, "200 OK", "", &glb())),
        ]
    });
    let jobs = project.jobs();
    assert!(matches!(
        jobs.submit(&client, "body", &project.request),
        Err(ProviderHttpError::Response { status: 429, .. })
    ));
    assert_eq!(
        project.jobs().status("body").unwrap().state,
        ProviderJobState::Approved
    );
    jobs.submit(&client, "body", &project.request).unwrap();
    jobs.poll(&client, "body").unwrap();
    let asset = project.folder.path().join("Original.glb");
    fs::write(&asset, b"original model content").unwrap();
    assert!(matches!(
        jobs.download(&client, "body", &asset),
        Err(ProviderHttpError::Output)
    ));
    assert_eq!(fs::read(&asset).unwrap(), b"original model content");
    assert!(matches!(
        project.jobs().status("body").unwrap().state,
        ProviderJobState::OutputAvailable { .. }
    ));
    server.join().unwrap();
}

fn tripo_request(project: &TestProject) -> PathBuf {
    let request = project.folder.path().join("tripo-request.json");
    fs::write(&request, br#"{"prompt":"Original adult character in an A-pose","model":"v3.1-20260211","texture":true,"pbr":true}"#).unwrap();
    request
}

fn tripo_detail(external_id: &str, status: &str, output: Value) -> Vec<u8> {
    serde_json::to_vec(&json!({"code":0,"data":{
        "task_id":"tripo-task",
        "type":"text_to_model",
        "status":status,
        "external_task_id":external_id,
        "output":output
    }}))
    .unwrap()
}

#[test]
fn tripo_submits_polls_downloads_and_attaches() {
    let project = TestProject::new();
    let jobs = ProviderJobs::open(&project.wizard_path, Generator::Tripo).unwrap();
    let request = tripo_request(&project);
    let plan = jobs.plan("tripo-body", &request, 30).unwrap();
    assert_eq!(plan.request.provider, Provider::Tripo);
    let external_id = plan.external_task_id.unwrap();
    assert_eq!(external_id.len(), 64);
    jobs.approve("tripo-body", &plan.review_digest).unwrap();
    let (client, server) = mock(Generator::Tripo, |root| {
        let output = json!({"model_url":format!("{root}/assets/tripo.glb?token=fixture")});
        let success = tripo_detail(&external_id, "success", output);
        let successful_poll = success.clone();
        let waiting = tripo_detail(&external_id, "running", Value::Null);
        vec![
            Box::new(move |headers, body, stream| {
                assert!(headers.starts_with("post /v3/generation/text-to-model "));
                assert!(headers.contains("authorization: bearer fixture-key"));
                assert_eq!(
                    serde_json::from_slice::<Value>(body).unwrap(),
                    json!({
                        "prompt":"Original adult character in an A-pose","model":"v3.1-20260211",
                        "texture":true,"pbr":true,"external_task_id":external_id
                    })
                );
                response(
                    stream,
                    "200 OK",
                    "",
                    br#"{"code":0,"data":{"task_id":"tripo-task"}}"#,
                );
            }),
            Box::new(move |headers, _, stream| {
                assert!(headers.starts_with("get /v3/tasks/tripo-task "));
                response(stream, "200 OK", "Retry-After: 4\r\n", &waiting);
            }),
            Box::new(move |_, _, stream| response(stream, "200 OK", "", &successful_poll)),
            Box::new(move |_, _, stream| response(stream, "200 OK", "", &success)),
            Box::new(|headers, _, stream| {
                assert!(headers.starts_with("get /assets/tripo.glb?token=fixture "));
                assert!(!headers.contains("authorization:"));
                response(stream, "200 OK", "", &glb());
            }),
        ]
    });
    let wrong_client = ProviderClient::new(Generator::Meshy, "fixture-key").unwrap();
    assert!(matches!(
        jobs.submit(&wrong_client, "tripo-body", &request),
        Err(ProviderHttpError::Ledger(ProviderJobError::Invalid))
    ));
    let received = jobs.submit(&client, "tripo-body", &request).unwrap();
    assert_eq!(
        received.state,
        ProviderJobState::InProgress {
            task: "tripo-task".into()
        }
    );
    let jobs = ProviderJobs::open(&project.wizard_path, Generator::Tripo).unwrap();
    assert_eq!(
        jobs.poll(&client, "tripo-body")
            .unwrap()
            .retry_after_seconds,
        Some(4)
    );
    assert!(matches!(
        jobs.poll(&client, "tripo-body").unwrap().state,
        ProviderJobState::OutputAvailable { .. }
    ));
    let file = project.folder.path().join("Tripo.glb");
    let complete = jobs.download(&client, "tripo-body", &file).unwrap();
    assert!(matches!(complete.state, ProviderJobState::Ready { .. }));
    let ledger_json = fs::read_to_string(complete.ledger).unwrap();
    assert!(!ledger_json.contains("token=fixture"));
    let ledger: ProviderJobLedger = serde_json::from_str(&ledger_json).unwrap();
    let wizard = PersonaWizard::attach_provider(
        &project.wizard_path,
        0,
        crate::wizard::Stage::Body,
        &file,
        &ledger,
        "tripo-body",
    )
    .unwrap();
    assert_eq!(
        wizard.stages[&crate::wizard::Stage::Body]
            .provider_receipt
            .as_ref()
            .unwrap()
            .provider,
        Provider::Tripo
    );
    server.join().unwrap();
}

#[test]
fn tripo_recovers_exact_external_id_and_reports_expired_output() {
    let project = TestProject::new();
    let jobs = ProviderJobs::open(&project.wizard_path, Generator::Tripo).unwrap();
    let request = tripo_request(&project);
    let first = jobs.plan("tripo-body", &request, 30).unwrap();
    let other = jobs.plan("duplicate", &request, 30).unwrap();
    assert_eq!(other.external_task_id, first.external_task_id);
    jobs.approve("tripo-body", &first.review_digest).unwrap();
    jobs.approve("duplicate", &other.review_digest).unwrap();

    let external_id = first.external_task_id.unwrap();
    let (client, server) = mock(Generator::Tripo, |_| {
        let success = tripo_detail(&external_id, "success", Value::Null);
        let wrong = tripo_detail("unrelated", "success", Value::Null);
        let mut expired: Value = serde_json::from_slice(&success).unwrap();
        expired["data"]["files_expired"] = json!(true);
        let expired = serde_json::to_vec(&expired).unwrap();
        vec![
            Box::new(|headers, _, _| {
                assert!(headers.starts_with("post /v3/generation/text-to-model "))
            }),
            Box::new(move |_, _, stream| response(stream, "200 OK", "", &wrong)),
            Box::new(move |_, _, stream| response(stream, "200 OK", "", &success)),
            Box::new(move |_, _, stream| response(stream, "200 OK", "", &expired)),
        ]
    });
    assert!(matches!(
        jobs.submit(&client, "tripo-body", &request),
        Err(ProviderHttpError::Transport)
    ));
    assert!(matches!(
        jobs.submit(&client, "duplicate", &request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::UnresolvedDuplicate
        ))
    ));
    assert!(matches!(
        jobs.recover(&client, "tripo-body", &request, "tripo-task"),
        Err(ProviderHttpError::RecoveryMismatch)
    ));
    assert!(matches!(
        jobs.recover(&client, "tripo-body", &request, "tripo-task")
            .unwrap()
            .state,
        ProviderJobState::OutputAvailable { .. }
    ));
    let file = project.folder.path().join("Expired.glb");
    assert!(matches!(
        jobs.download(&client, "tripo-body", &file),
        Err(ProviderHttpError::Expired)
    ));
    assert!(!file.exists());
    server.join().unwrap();
}

fn no_request_client(generator: Generator) -> (ProviderClient, TcpListener) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let root = format!("http://{}", listener.local_addr().unwrap());
    let mut client = ProviderClient::new(generator, "fixture-key").unwrap();
    match generator {
        Generator::Meshy => client.api = format!("{root}/openapi/v2"),
        Generator::Tripo => client.api = format!("{root}/v3"),
    }
    client.assets = vec![format!("{root}/assets/")];
    client.agent = Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(1)))
        .build()
        .into();
    (client, listener)
}

fn assert_no_connection(listener: &TcpListener) {
    assert!(matches!(
        listener.accept(),
        Err(error) if error.kind() == io::ErrorKind::WouldBlock
    ));
}

#[test]
fn capability_grant_revoke_blocks_future_work_and_requires_approval() {
    let project = TestProject::new();
    let jobs = project.jobs();
    let plan = jobs.plan("body", &project.request, 30).unwrap();

    // A capability is transport permission, not approval. Granting it on a
    // Draft job still refuses submission before any network attempt.
    let granted = jobs.grant_capability("body", &plan.review_digest).unwrap();
    assert_eq!(granted.state, ProviderCapabilityState::Granted);
    assert_eq!(granted.job, "body");
    assert_eq!(granted.provider, Provider::Meshy);
    assert_eq!(granted.operation, Operation::Generate);
    assert_eq!(granted.project, jobs.files.project);
    assert_eq!(
        jobs.capability("body").unwrap().unwrap().state,
        ProviderCapabilityState::Granted
    );
    let (client, listener) = no_request_client(Generator::Meshy);
    assert!(matches!(
        jobs.submit(&client, "body", &project.request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    assert_no_connection(&listener);
    assert_eq!(jobs.status("body").unwrap().state, ProviderJobState::Draft);

    // Explicit approval grants the capability and permits the real (loopback)
    // submission. The provider receives the call only after approval.
    jobs.approve("body", &plan.review_digest).unwrap();
    assert_eq!(
        jobs.capability("body").unwrap().unwrap().state,
        ProviderCapabilityState::Granted
    );
    let (client, server) = mock(Generator::Meshy, |_| {
        vec![Box::new(|headers, _, stream| {
            assert!(headers.starts_with("post /openapi/v2/text-to-3d "));
            response(
                stream,
                "202 Accepted",
                "",
                &task("PENDING", Value::Null, Value::Null),
            );
        })]
    });
    assert_eq!(
        jobs.submit(&client, "body", &project.request)
            .unwrap()
            .state,
        ProviderJobState::InProgress {
            task: "task-a".into()
        }
    );
    server.join().unwrap();

    // Revocation is persisted, survives reopening, and blocks the next poll
    // before any socket connection is attempted.
    let revoked = jobs.revoke_capability("body").unwrap();
    assert_eq!(revoked.state, ProviderCapabilityState::Revoked);
    let reopened = project.jobs();
    assert_eq!(
        reopened.capability("body").unwrap().unwrap().state,
        ProviderCapabilityState::Revoked
    );
    let (blocked_client, blocked_listener) = no_request_client(Generator::Meshy);
    assert!(matches!(
        reopened.poll(&blocked_client, "body"),
        Err(ProviderHttpError::CapabilityRevoked)
    ));
    assert_no_connection(&blocked_listener);
    assert_eq!(
        reopened.status("body").unwrap().state,
        ProviderJobState::InProgress {
            task: "task-a".into()
        }
    );

    // Explicit re-grant is possible and resumes provider work.
    reopened
        .grant_capability("body", &plan.review_digest)
        .unwrap();
    assert_eq!(
        reopened.capability("body").unwrap().unwrap().state,
        ProviderCapabilityState::Granted
    );
    let (client, server) = mock(Generator::Meshy, |_| {
        vec![Box::new(|headers, _, stream| {
            assert!(headers.starts_with("get /openapi/v2/tasks/task-a "));
            response(
                stream,
                "200 OK",
                "",
                &task("IN_PROGRESS", Value::Null, Value::Null),
            );
        })]
    });
    assert!(matches!(
        reopened.poll(&client, "body").unwrap().state,
        ProviderJobState::InProgress { .. }
    ));
    server.join().unwrap();

    // An approved job with no persisted capability grant is stopped before
    // begin_submission is saved or any network call is made.
    let project2 = TestProject::new();
    let jobs2 = project2.jobs();
    let plan2 = jobs2.plan("ungranted", &project2.request, 30).unwrap();
    jobs2.approve("ungranted", &plan2.review_digest).unwrap();
    fs::remove_file(&jobs2.files.capabilities).unwrap();
    let (client2, listener2) = no_request_client(Generator::Meshy);
    assert!(matches!(
        jobs2.submit(&client2, "ungranted", &project2.request),
        Err(ProviderHttpError::CapabilityNotGranted)
    ));
    assert_no_connection(&listener2);
    assert_eq!(
        jobs2.status("ungranted").unwrap().state,
        ProviderJobState::Approved
    );

    // Repeating approve does not silently undo a revocation; only explicit
    // grant_capability does. Submission stays blocked and Approved on disk.
    let project3 = TestProject::new();
    let jobs3 = project3.jobs();
    let plan3 = jobs3.plan("replay", &project3.request, 30).unwrap();
    jobs3.approve("replay", &plan3.review_digest).unwrap();
    jobs3.revoke_capability("replay").unwrap();
    jobs3.approve("replay", &plan3.review_digest).unwrap();
    assert_eq!(
        jobs3.capability("replay").unwrap().unwrap().state,
        ProviderCapabilityState::Revoked
    );
    assert!(matches!(
        jobs3.grant_capability("replay", "wrong-review"),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::ApprovalMismatch
        ))
    ));
    let (client3, listener3) = no_request_client(Generator::Meshy);
    assert!(matches!(
        jobs3.submit(&client3, "replay", &project3.request),
        Err(ProviderHttpError::CapabilityRevoked)
    ));
    assert_no_connection(&listener3);
    assert_eq!(
        jobs3.status("replay").unwrap().state,
        ProviderJobState::Approved
    );
}

const RESTART_WIZARD: &str = "SP_PROVIDER_RESTART_WIZARD";
const RESTART_REQUEST: &str = "SP_PROVIDER_RESTART_REQUEST";
const RESTART_MARKER: &str = "SP_PROVIDER_RESTART_MARKER";
const RESTART_TEST: &str =
    "provider_http::tests::fresh_process_restart_reconciliation_blocks_duplicate_pending_cost";

fn restart_reconcile_child(wizard: &Path, request: &Path) {
    let jobs = ProviderJobs::open(wizard, Generator::Meshy).unwrap();
    assert_eq!(
        jobs.status("photo-fit").unwrap().state,
        ProviderJobState::Submitting
    );
    assert_eq!(
        jobs.status("duplicate").unwrap().state,
        ProviderJobState::Approved
    );
    assert_eq!(
        jobs.capability("duplicate").unwrap().unwrap().state,
        ProviderCapabilityState::Granted
    );

    // Reconcile before resubmitting: the persisted Submitting intent of a
    // different job with the same provider/operation/project/payload blocks
    // the duplicate locally, with no socket connection attempted.
    let (client, listener) = no_request_client(Generator::Meshy);
    assert!(matches!(
        jobs.submit(&client, "duplicate", request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::UnresolvedDuplicate
        ))
    ));
    assert_no_connection(&listener);
    let (client, listener) = no_request_client(Generator::Meshy);
    assert!(matches!(
        jobs.submit(&client, "photo-fit", request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::InvalidTransition
        ))
    ));
    assert_no_connection(&listener);
    assert_eq!(
        jobs.status("duplicate").unwrap().state,
        ProviderJobState::Approved
    );

    // Reconcile the ambiguous submission with the existing provider task,
    // then verify the pending cost still blocks a duplicate resubmit.
    let payload: Value = serde_json::from_slice(
        &jobs
            .payload_request(&fs::read(request).unwrap())
            .unwrap()
            .payload,
    )
    .unwrap();
    let (client, server) = mock(Generator::Meshy, |_| {
        let payload = payload.clone();
        vec![Box::new(move |headers, _, stream| {
            assert!(headers.starts_with("get /openapi/v2/tasks/task-a "));
            response(
                stream,
                "200 OK",
                "Retry-After: 6\r\n",
                &task("IN_PROGRESS", payload.clone(), Value::Null),
            );
        })]
    });
    let recovered = jobs
        .recover(&client, "photo-fit", request, "task-a")
        .unwrap();
    assert_eq!(
        recovered.state,
        ProviderJobState::InProgress {
            task: "task-a".into()
        }
    );
    assert_eq!(recovered.retry_after_seconds, Some(6));
    server.join().unwrap();

    let (client, listener) = no_request_client(Generator::Meshy);
    assert!(matches!(
        jobs.submit(&client, "duplicate", request),
        Err(ProviderHttpError::Ledger(
            ProviderJobError::UnresolvedDuplicate
        ))
    ));
    assert_no_connection(&listener);
    assert_eq!(
        jobs.status("duplicate").unwrap().state,
        ProviderJobState::Approved
    );
    let ledger = fs::read_to_string(&jobs.files.ledger).unwrap();
    assert!(!ledger.contains("fixture-key"));
    assert!(!ledger.contains("An original character in a canvas jacket"));
    let capabilities = fs::read_to_string(&jobs.files.capabilities).unwrap();
    assert!(!capabilities.contains("fixture-key"));
}

#[test]
fn fresh_process_restart_reconciliation_blocks_duplicate_pending_cost() {
    if let (Ok(wizard), Ok(request), Ok(marker)) = (
        std::env::var(RESTART_WIZARD),
        std::env::var(RESTART_REQUEST),
        std::env::var(RESTART_MARKER),
    ) {
        restart_reconcile_child(Path::new(&wizard), Path::new(&request));
        fs::write(marker, b"child ran").unwrap();
        std::process::exit(0);
    }

    let project = TestProject::new();
    let jobs = project.jobs();
    project.approve("photo-fit");
    project.approve("duplicate");
    // The provider receives the request but no response: this leaves the
    // durable ledger in Submitting for the whole rest of the test.
    let (client, server) = mock(Generator::Meshy, |_| {
        vec![Box::new(|headers, _, _| {
            assert!(headers.starts_with("post /openapi/v2/text-to-3d "));
        })]
    });
    assert!(matches!(
        jobs.submit(&client, "photo-fit", &project.request),
        Err(ProviderHttpError::Transport)
    ));
    server.join().unwrap();
    assert_eq!(
        jobs.status("photo-fit").unwrap().state,
        ProviderJobState::Submitting
    );
    assert_eq!(
        jobs.status("duplicate").unwrap().state,
        ProviderJobState::Approved
    );

    let marker = project.folder.path().join("restart-child-ran.txt");
    let child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", RESTART_TEST, "--nocapture"])
        .env(RESTART_WIZARD, &project.wizard_path)
        .env(RESTART_REQUEST, &project.request)
        .env(RESTART_MARKER, &marker)
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "fresh restart child failed: {}\n{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );
    assert!(
        marker.is_file(),
        "fresh child did not run the exact restart test: {}\n{}",
        String::from_utf8_lossy(&child.stdout),
        String::from_utf8_lossy(&child.stderr)
    );

    // The child reconciled the original task; the pending cost still blocks
    // the duplicate and no second Submitting/InProgress intent was created.
    assert_eq!(
        jobs.status("photo-fit").unwrap().state,
        ProviderJobState::InProgress {
            task: "task-a".into()
        }
    );
    assert_eq!(
        jobs.status("duplicate").unwrap().state,
        ProviderJobState::Approved
    );
    let ledger: ProviderJobLedger =
        serde_json::from_str(&fs::read_to_string(&jobs.files.ledger).unwrap()).unwrap();
    let pending = ledger
        .iter()
        .filter(|(_, job)| {
            matches!(
                job.state(),
                ProviderJobState::Submitting
                    | ProviderJobState::InProgress { .. }
                    | ProviderJobState::OutputAvailable { .. }
            )
        })
        .count();
    assert_eq!(pending, 1, "only the original task may be pending");
    let ledger_text = fs::read_to_string(&jobs.files.ledger).unwrap();
    assert!(!ledger_text.contains("fixture-key"));
    assert!(!ledger_text.contains("An original character in a canvas jacket"));
}
