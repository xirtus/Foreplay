use std::{
    cell::Cell,
    cell::RefCell,
    path::PathBuf,
    time::{Duration, Instant},
};

use egui::accesskit::{Action, ActionRequest, TreeId};

use super::{PREVIEW_SIZE, fs};
use crate::persona_studio::SourceIntake;

#[test]
fn petite_wardrobe_color_reopens_without_touching_other_materials() {
    let Some(source) = std::env::var_os("FOREPLAY_PETITE_WARDROBE_FIXTURE").map(PathBuf::from)
    else {
        eprintln!("Set FOREPLAY_PETITE_WARDROBE_FIXTURE to the original Petite 01 GLB.");
        return;
    };
    let original = fs::read(&source).unwrap();
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let mut intake = SourceIntake::default();
    intake.open(source.clone(), &ctx);
    let captured = RefCell::new(None);
    let time = Cell::new(0.0);
    let frame = |intake: &mut SourceIntake, events| {
        time.set(time.get() + 0.25);
        let mut output = ctx.run_ui(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 1600.0),
                )),
                time: Some(time.get()),
                events,
                ..Default::default()
            },
            |ui| intake.draw(ui, false),
        );
        if let Some(tex) = &intake.texture
            && let Some(delta) = output
                .textures_delta
                .set
                .get(&tex.id())
                .and_then(|items| items.last())
        {
            let egui::ImageData::Color(image) = &delta.image;
            *captured.borrow_mut() = Some(image.clone());
        }
        output.textures_delta.clear();
        output.platform_output.accesskit_update.unwrap().nodes
    };
    let wait = |intake: &mut SourceIntake| {
        let deadline = Instant::now() + Duration::from_secs(65);
        while intake.pending.is_some() || intake.morph_pending.is_some() {
            frame(intake, vec![]);
            assert!(Instant::now() < deadline, "Studio preview did not complete");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(intake.preview_error.is_none(), "{:?}", intake.preview_error);
    };
    let locate = |intake: &mut SourceIntake, label: &str| {
        let timeout = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(node) = frame(intake, vec![])
                .into_iter()
                .find(|(_, node)| node.label() == Some(label) || node.placeholder() == Some(label))
            {
                break node;
            }
            assert!(Instant::now() < timeout, "Missing Studio control {label}");
        }
    };
    let event = |intake: &mut SourceIntake, label: &str| {
        let (target_node, _) = locate(intake, label);
        egui::Event::AccessKitActionRequest(ActionRequest {
            action: Action::Click,
            data: None,
            target_node,
            target_tree: TreeId::ROOT,
        })
    };

    wait(&mut intake);
    let baseline = captured.borrow().as_ref().unwrap().clone();
    let outfit = event(&mut intake, "Outfit materials");
    frame(&mut intake, vec![outfit]);
    let top = event(&mut intake, "Sand crop top");
    frame(&mut intake, vec![top]);
    let (_, input) = locate(&mut intake, "Base color hex");
    let bounds = input.bounds().unwrap();
    let position = egui::pos2(
        ((bounds.x0 + bounds.x1) * 0.5) as f32,
        ((bounds.y0 + bounds.y1) * 0.5) as f32,
    );
    let click = |pressed| egui::Event::PointerButton {
        pos: position,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    frame(
        &mut intake,
        vec![
            egui::Event::PointerMoved(position),
            click(true),
            click(false),
        ],
    );
    frame(
        &mut intake,
        vec![
            egui::Event::Key {
                key: egui::Key::A,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::COMMAND,
            },
            egui::Event::Text("#2765c4".into()),
        ],
    );
    wait(&mut intake);
    let dyed = captured.borrow().as_ref().unwrap().clone();
    let changed = baseline
        .pixels
        .iter()
        .zip(&dyed.pixels)
        .filter(|(before, after)| before != after)
        .count();
    assert!(
        changed > 1000 && changed < 30000,
        "Changed {changed} Studio pixels"
    );
    eprintln!("Native Studio changed {changed} pixels using the Sand crop top jersey swatch.");

    let requested_output = std::env::var_os("FOREPLAY_PETITE_WARDROBE_OUTPUT");
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let output = requested_output.as_ref().map_or_else(
        || std::env::temp_dir().join(format!("persona-petite-wardrobe-{stamp}")),
        PathBuf::from,
    );
    fs::create_dir(&output).unwrap();
    let revised = output.join("Character.glb");
    intake.export_path = revised.to_string_lossy().into_owned();
    let save = event(&mut intake, "Save GLB copy");
    frame(&mut intake, vec![save]);
    assert!(
        matches!(intake.morph_status, Some(Ok(_))),
        "{:?}",
        intake.morph_status
    );

    let stored = fs::read(&revised).unwrap();
    let before = gltf::binary::Glb::from_slice(&original).unwrap();
    let after = gltf::binary::Glb::from_slice(&stored).unwrap();
    assert_eq!(before.bin, after.bin);
    let before: serde_json::Value = serde_json::from_slice(&before.json).unwrap();
    let mut after: serde_json::Value = serde_json::from_slice(&after.json).unwrap();
    assert_eq!(after["materials"][12]["name"], "jersey");
    let actual: [f32; 4] = serde_json::from_value(
        after["materials"][12]["pbrMetallicRoughness"]["baseColorFactor"].clone(),
    )
    .unwrap();
    let expected = [0x27, 0x65, 0xc4].map(egui::ecolor::linear_f32_from_gamma_u8);
    assert_eq!(actual[..3], expected);
    assert_eq!(actual[3], 1.0);
    after["materials"][12]["pbrMetallicRoughness"]["baseColorFactor"] =
        before["materials"][12]["pbrMetallicRoughness"]["baseColorFactor"].clone();
    assert_eq!(before, after);
    assert_eq!(fs::read(&source).unwrap(), original);

    let reset = event(&mut intake, "Reset color");
    frame(&mut intake, vec![reset]);
    wait(&mut intake);
    assert_eq!(captured.borrow().as_ref().unwrap().pixels, baseline.pixels);
    intake.open(revised, &ctx);
    wait(&mut intake);
    assert_eq!(captured.borrow().as_ref().unwrap().pixels, dyed.pixels);
    if requested_output.is_some() {
        for (name, preview) in [
            ("Studio - Original.png", baseline),
            ("Studio - Jersey dye.png", dyed),
        ] {
            let pixels = preview
                .pixels
                .iter()
                .flat_map(|pixel| pixel.to_srgba_unmultiplied())
                .collect::<Vec<_>>();
            image::save_buffer(
                output.join(name),
                &pixels,
                PREVIEW_SIZE,
                PREVIEW_SIZE,
                image::ColorType::Rgba8,
            )
            .unwrap();
        }
    } else {
        fs::remove_dir_all(output).unwrap();
    }
}
