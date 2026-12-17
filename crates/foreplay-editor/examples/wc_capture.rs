//! Capture the live egui Worldcraft shell without a desktop window or focus changes.
//! cargo run -p foreplay-editor --example wc_capture --release -- /tmp [--all]
//! Use --all to include secondary panels, specialist drawers and the agent.

use std::{error::Error, path::PathBuf};

use eframe::{egui_wgpu, icon_data::IconDataExt, wgpu};
use foreplay_editor::{
    ForeplayEditorApp,
    worldcraft::{InspectorDepth, StudioTrayTab, WorkspaceShell, install_icons},
};

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&dir)?;
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let device = gpu.device().ok_or("No hardware adapter for egui capture")?;
    let queue = gpu.queue().ok_or("Missing GPU queue")?;
    let mut cases = vec![
        (InspectorDepth::Quick, None, "Quick"),
        (InspectorDepth::Pro, None, "Pro"),
        (
            InspectorDepth::Pro,
            Some(StudioTrayTab::AddCatalog),
            "AddCatalog",
        ),
    ];
    if std::env::args().any(|arg| arg == "--all") {
        cases.push((InspectorDepth::Wiring, None, "Wiring"));
        for name in ["HUD", "World", "Panels", "Quad", "Agent", "Console"] {
            cases.push((InspectorDepth::Quick, None, name));
        }
        for (tab, name) in [
            (StudioTrayTab::Animation, "Animation"),
            (StudioTrayTab::Script, "Script"),
            (StudioTrayTab::AiAgent, "LocalAgent"),
            (StudioTrayTab::Audio, "Audio"),
            (StudioTrayTab::Debug, "Debug"),
            (StudioTrayTab::Shader, "Shader"),
        ] {
            cases.push((InspectorDepth::Quick, Some(tab), name));
        }
    }
    for [width, height] in [[1440, 900], [960, 600]] {
        for &(depth, tray, case) in &cases {
            for symbolic in [true, false] {
                let mut app = ForeplayEditorApp::new("ForeplayParkDemo");
                app.populate_starter_scene();
                assert!(app.selected_node.is_some());
                app.worldcraft.shell = WorkspaceShell::Worldcraft;
                app.worldcraft.outliner_open = true;
                app.worldcraft.inspector_depth = depth;
                app.worldcraft.active_tray = tray;
                app.worldcraft.symbolic = symbolic;
                app.worldcraft.hud_designer_open = matches!(case, "HUD" | "Panels");
                app.worldcraft.world_settings_open = matches!(case, "World" | "Panels");
                app.worldcraft.cmd_bar_open = case == "Console";
                app.worldcraft.quad_viewport = case == "Quad";
                if case == "Agent" {
                    let anchor = egui::pos2(width as f32 * 0.5, height as f32 * 0.48);
                    foreplay_editor::worldcraft::spatial_agent::open_at(
                        &mut app,
                        anchor,
                        [0.0, 0.0, 0.0],
                    );
                    app.worldcraft.spatial_agent.prompt = "Build a cafe pergola".into();
                }
                let png = capture(&mut app, device, queue, width, height)?;
                let layout = if symbolic { "symbols" } else { "labels" };
                let file = dir.join(format!(
                    "worldcraft-native-{width}x{height}-{layout}-{case}.png"
                ));
                std::fs::write(&file, png)?;
                println!("{}", file.display());
            }
        }
    }
    Ok(())
}

fn capture(
    app: &mut ForeplayEditorApp,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
) -> Result<Vec<u8>, Box<dyn Error>> {
    let ctx = egui::Context::default();
    install_icons(&ctx);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut renderer = egui_wgpu::Renderer::new(device, format, Default::default());
    let screen = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [width, height],
        pixels_per_point: 1.0,
    };
    let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width as f32, height as f32));
    // Reuse one Context while areas measure, settle and finish opening.
    let mut shapes = Vec::new();
    for step in 0..8 {
        let input = egui::RawInput {
            screen_rect: Some(rect),
            time: Some(step as f64 / 10.0),
            ..Default::default()
        };
        let mut out = ctx.run_ui(input, |ui| app.render_ui(ui));
        for (id, deltas) in out.textures_delta.set.drain() {
            for delta in deltas {
                renderer.update_texture(device, queue, id, &delta);
            }
        }
        out.textures_delta.clear();
        shapes = out.shapes;
    }
    let jobs = ctx.tessellate(shapes, screen.pixels_per_point);
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Worldcraft capture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let extra = renderer.update_buffers(device, queue, &mut encoder, &jobs, &screen);
    {
        let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &target.create_view(&Default::default()),
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            ..Default::default()
        });
        renderer.render(&mut pass.forget_lifetime(), &jobs, &screen);
    }
    let row_bytes = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Worldcraft readback"),
        size: u64::from(height) * u64::from(row_bytes),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        target.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                bytes_per_row: Some(row_bytes),
                ..Default::default()
            },
        },
        target.size(),
    );
    queue.submit(extra.into_iter().chain([encoder.finish()]));
    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    })?;
    receiver.recv()??;
    let rgba = slice
        .get_mapped_range()?
        .chunks_exact(row_bytes as usize)
        .flat_map(|row| row[..width as usize * 4].iter().copied())
        .collect();
    readback.unmap();
    Ok(egui::IconData {
        width,
        height,
        rgba,
    }
    .to_png_bytes()?)
}
