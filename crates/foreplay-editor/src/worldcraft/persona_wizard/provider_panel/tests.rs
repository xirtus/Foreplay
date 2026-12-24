use super::*;

use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crate::worldcraft::persona_wizard::{WizardPanel, tests::click};
use super_persona::{CharacterSourceOrigin, CharacterSourceProvenance};

struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "persona-wizard-provider-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn model() -> Vec<u8> {
    let json = br#"{"asset":{"version":"2.0"}} "#;
    let mut data = b"glTF\x02\x00\x00\x00".to_vec();
    data.extend_from_slice(&((20 + json.len()) as u32).to_le_bytes());
    data.extend_from_slice(&(json.len() as u32).to_le_bytes());
    data.extend_from_slice(b"JSON");
    data.extend_from_slice(json);
    data
}

fn refresh(ctx: &egui::Context, panel: &mut WizardPanel) -> Vec<egui::epaint::ClippedShape> {
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 900.0));
    let mut output = ctx.run_ui(
        egui::RawInput {
            screen_rect: Some(screen),
            ..Default::default()
        },
        |_| {
            panel.draw(ctx);
        },
    );
    output.textures_delta.clear();
    output.shapes
}

fn contains_text(shapes: &[egui::epaint::ClippedShape], expected: &str) -> bool {
    fn found(shape: &egui::Shape, expected: &str) -> bool {
        match shape {
            egui::Shape::Text(text) => text.galley.job.text.contains(expected),
            egui::Shape::Vec(shapes) => shapes.iter().any(|shape| found(shape, expected)),
            _ => false,
        }
    }
    shapes.iter().any(|item| found(&item.shape, expected))
}

fn settled(ctx: &egui::Context, panel: &mut WizardPanel) {
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        refresh(ctx, panel);
        if panel.providers.pending.is_none() {
            break;
        }
        assert!(Instant::now() < until, "provider job failed to return");
        thread::sleep(Duration::from_millis(5));
    }
    assert!(
        !matches!(&panel.providers.status, Some(Err(_))),
        "{:?}",
        panel.providers.status
    );
}

#[test]
fn graphical_provider_wizard_reviews_approves_submits_and_imports() {
    let folder = Folder::new();
    let path = folder.0.join("Provider study.wizard.json");
    let image_path = folder.0.join("Front swatch.png");
    image::RgbImage::from_pixel(40, 40, image::Rgb([31, 102, 159]))
        .save(&image_path)
        .unwrap();
    let wizard = PersonaWizard::create(&path, "Provider study").unwrap();
    let wizard = PersonaWizard::record_local(
        &path,
        wizard.revision,
        Stage::Front,
        &image_path,
        CharacterSourceProvenance {
            origin: CharacterSourceOrigin::Local,
            label: "Generated swatch".into(),
        },
    )
    .unwrap();
    let wizard =
        PersonaWizard::review(&path, wizard.revision, Stage::Front, Review::Approved).unwrap();
    let source = wizard.stages[&Stage::Front].sha256.clone();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let requests = Arc::new(AtomicUsize::new(0));
    let observed = requests.clone();
    let server = thread::spawn(move || {
        for index in 0..4 {
            let timeout = Instant::now() + Duration::from_secs(8);
            let stream = loop {
                match listener.accept() {
                    Ok((stream, _)) => break stream,
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(Instant::now() < timeout, "missing API request {index}");
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("{error}"),
                }
            };
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(4)))
                .unwrap();
            let mut inbound = BufReader::new(stream);
            let mut header = String::new();
            inbound.read_line(&mut header).unwrap();
            let mut length = 0;
            loop {
                let mut line = String::new();
                assert_ne!(inbound.read_line(&mut line).unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
                if let Some(content_length) =
                    line.to_ascii_lowercase().strip_prefix("content-length:")
                {
                    length = content_length.trim().parse::<usize>().unwrap();
                }
            }
            let mut body = vec![0; length];
            inbound.read_exact(&mut body).unwrap();
            let (status, response) = match index {
                0 => {
                    assert!(header.starts_with("POST /openapi/v2/multi-image-to-3d "));
                    let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(payload["ai_model"], "meshy-7.5");
                    assert_eq!(payload["image_urls"].as_array().unwrap().len(), 1);
                    assert!(
                        payload["image_urls"][0]
                            .as_str()
                            .unwrap()
                            .starts_with("data:image/png;base64,")
                    );
                    (
                        "202 Accepted",
                        br#"{"id":"studio-fixture","status":"PENDING","type":"multi-image-to-3d"}"#
                            .to_vec(),
                    )
                }
                1 | 2 => {
                    assert!(header.starts_with("GET /openapi/v2/tasks/studio-fixture "));
                    ("200 OK", serde_json::to_vec(&serde_json::json!({
                        "id": "studio-fixture", "status": "SUCCEEDED", "type": "multi-image-to-3d",
                        "output": {"model_urls": {"glb": format!("http://{address}/assets/output.glb")}}
                    })).unwrap())
                }
                _ => {
                    assert!(header.starts_with("GET /assets/output.glb "));
                    ("200 OK", model())
                }
            };
            observed.fetch_add(1, Ordering::SeqCst);
            let mut stream = inbound.into_inner();
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                response.len()
            )
            .unwrap();
            stream.write_all(&response).unwrap();
        }
    });

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut panel = WizardPanel {
        open: true,
        current: Some((path.clone(), wizard.clone())),
        providers: ProviderPanel {
            project: Some((path.clone(), wizard.project_id)),
            clients: JobClients {
                loopback: Some(address),
            },
            form: Form {
                job: "provider-fixture".into(),
                estimate: "30".into(),
                ..Default::default()
            },
            output: "Generated.glb".into(),
            ..Default::default()
        },
        ..Default::default()
    };
    click(&ctx, &mut panel, "Provider generation");
    for _ in 0..20 {
        refresh(&ctx, &mut panel);
    }
    click(&ctx, &mut panel, "Plan provider request");
    settled(&ctx, &mut panel);
    let planned = &panel
        .providers
        .planned
        .as_ref()
        .unwrap_or_else(|| panic!("Missing provider plan: {:?}", panel.providers))
        .1;
    assert_eq!(planned.model.as_deref(), Some("meshy-7.5"));
    assert_eq!(planned.references[0].sha256, source);
    assert_eq!(planned.request.estimate.units, 30);
    let paint = refresh(&ctx, &mut panel);
    assert!(contains_text(&paint, "Model meshy-7.5"));
    assert!(contains_text(&paint, &source));
    assert!(contains_text(&paint, "30 Meshy credits"));
    let jobs = ProviderJobs::open(&path, Generator::Meshy).unwrap();
    assert_eq!(
        jobs.status("provider-fixture").unwrap().state,
        ProviderJobState::Draft
    );
    assert_eq!(requests.load(Ordering::SeqCst), 0);
    click(&ctx, &mut panel, "Approve provider request");
    assert_eq!(
        jobs.status("provider-fixture").unwrap().state,
        ProviderJobState::Draft
    );
    click(
        &ctx,
        &mut panel,
        "I reviewed the charge in my provider account",
    );
    click(&ctx, &mut panel, "Approve provider request");
    settled(&ctx, &mut panel);
    assert_eq!(
        jobs.status("provider-fixture").unwrap().state,
        ProviderJobState::Approved
    );
    assert_eq!(requests.load(Ordering::SeqCst), 0);
    panel.providers.form.model = "meshy-7.1".into();
    click(&ctx, &mut panel, "Submit provider request");
    assert_eq!(requests.load(Ordering::SeqCst), 0);
    panel.providers.form.model = "meshy-7.5".into();
    click(&ctx, &mut panel, "Submit provider request");
    settled(&ctx, &mut panel);
    assert_eq!(requests.load(Ordering::SeqCst), 1);
    assert!(matches!(
        jobs.status("provider-fixture").unwrap().state,
        ProviderJobState::InProgress { .. }
    ));
    click(&ctx, &mut panel, "Poll provider job");
    settled(&ctx, &mut panel);
    click(&ctx, &mut panel, "Save provider result");
    settled(&ctx, &mut panel);
    assert_eq!(fs::read(folder.0.join("Generated.glb")).unwrap(), model());
    click(&ctx, &mut panel, "Add result for review");
    settled(&ctx, &mut panel);
    let revised = PersonaWizard::open(&path).unwrap();
    let body = &revised.stages[&Stage::Body];
    assert_eq!(body.review, Review::Pending);
    assert_eq!(
        body.provider_receipt.as_ref().unwrap().task,
        "studio-fixture"
    );
    assert_eq!(requests.load(Ordering::SeqCst), 4);
    server.join().unwrap();
}
