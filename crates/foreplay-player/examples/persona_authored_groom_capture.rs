use std::{
    fs, io,
    path::{Path, PathBuf},
};

use foreplay_ir::IrScene;
use foreplay_player::{PlayerRuntime, portable_persona::PortablePersonaScene};
use foreplay_render::{
    HardwareSceneConfig, ZeroCopyViewportBridge,
    gpu_scratch::{copy_mapped_bytes_into, create_readback_buffer, map_and_wait_read_buffers},
    unified_pipeline::UnifiedRenderFrameOutput,
};

const FRAME_SIZE: u32 = 512;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let scene = PathBuf::from(args.next().ok_or("expected groom scene path")?);
    let reference = PathBuf::from(args.next().ok_or("expected groom-free scene path")?);
    let output = PathBuf::from(args.next().ok_or("expected a new output directory")?);
    fs::create_dir(&output)?;

    let mut groom = load_player(&scene)?;
    let mut reference = load_player(&reference)?;
    let counts = groom
        .portable_personas()
        .instances()
        .values()
        .find_map(|instance| instance.authored_groom_counts())
        .ok_or("the groom scene has no authored groom")?;
    if reference
        .portable_personas()
        .instances()
        .values()
        .any(|instance| instance.authored_groom_counts().is_some())
    {
        return Err("the reference scene must have no authored groom".into());
    }
    print_groom_budget(&groom, counts);

    let neutral = capture(&mut groom, &output, "Player - Neutral")?;
    let neutral_reference = capture(&mut reference, &output, "Player - Neutral without groom")?;
    for _ in 0..36 {
        groom.step_frame(1.0 / 60.0);
        reference.step_frame(1.0 / 60.0);
    }
    let posed = capture(&mut groom, &output, "Player - Neck pose")?;
    let posed_reference = capture(&mut reference, &output, "Player - Neck pose without groom")?;
    let changes = [
        changed(&neutral, &neutral_reference),
        changed(&posed, &posed_reference),
        changed(&neutral, &posed),
    ];
    for (name, count) in [
        ("neutral groom coverage", changes[0]),
        ("posed groom coverage", changes[1]),
        ("groomed frame changes with pose", changes[2]),
    ] {
        println!("{name}: {count} pixels");
        if count == 0 {
            return Err(format!("{name} had no visible changes").into());
        }
    }
    if neutral.telemetry.draw_calls != neutral_reference.telemetry.draw_calls + 2
        || posed.telemetry.draw_calls != posed_reference.telemetry.draw_calls + 2
    {
        return Err("expected the Hero Strand depth and color draws".into());
    }
    let groom_window =
        render_zero_copy(&mut groom, &output.join("Player Viewport - Neck pose.png"))?;
    let reference_window = render_zero_copy(
        &mut reference,
        &output.join("Player Viewport - Neck pose without groom.png"),
    )?;
    if groom_window.telemetry.draw_calls != reference_window.telemetry.draw_calls + 2
        || !groom_window.rgba8.is_empty()
        || !groom_window.hdr_rgba32f.is_empty()
    {
        return Err("expected both Hero Strand draws in the zero-copy raster".into());
    }
    println!(
        "{} zero-copy viewport: {} draws on the posed groom",
        groom_window.telemetry.backend, groom_window.telemetry.draw_calls
    );
    Ok(())
}

fn render_zero_copy(
    player: &mut PlayerRuntime,
    output: &Path,
) -> Result<UnifiedRenderFrameOutput, Box<dyn std::error::Error>> {
    let mut viewport = ZeroCopyViewportBridge::new();
    let device = player
        .render_device
        .device()
        .ok_or("no Player GPU device")?;
    viewport.ensure_target(device, FRAME_SIZE, FRAME_SIZE);
    let frame = player
        .render_windowed_raster(&mut viewport, &mut HardwareSceneConfig::default())
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let device = player
        .render_device
        .device()
        .ok_or("no Player GPU device")?;
    let queue = player.render_device.queue().ok_or("no Player GPU queue")?;
    let texture = viewport.texture().ok_or("no Player viewport texture")?;
    let bytes_per_row = FRAME_SIZE * 4;
    let buffer = create_readback_buffer(
        device,
        "Player viewport evidence",
        u64::from(bytes_per_row * FRAME_SIZE),
    );
    let mut copy = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Player viewport evidence readback"),
    });
    copy.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(FRAME_SIZE),
            },
        },
        wgpu::Extent3d {
            width: FRAME_SIZE,
            height: FRAME_SIZE,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(copy.finish()));
    map_and_wait_read_buffers(device, &[&buffer])
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    let mut rgba = Vec::new();
    copy_mapped_bytes_into(&buffer, (bytes_per_row * FRAME_SIZE) as usize, &mut rgba)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    image::save_buffer(
        output,
        &rgba,
        FRAME_SIZE,
        FRAME_SIZE,
        image::ColorType::Rgba8,
    )?;
    Ok(frame)
}

fn load_player(path: &Path) -> Result<PlayerRuntime, Box<dyn std::error::Error>> {
    let scene = IrScene::from_fscn_str(&fs::read_to_string(path)?).map_err(io::Error::other)?;
    let personas = PortablePersonaScene::load(path, &scene).map_err(io::Error::other)?;
    let mut player = PlayerRuntime::new(scene);
    player.set_portable_personas(personas);
    Ok(player)
}

fn capture(
    player: &mut PlayerRuntime,
    output: &Path,
    name: &str,
) -> Result<UnifiedRenderFrameOutput, Box<dyn std::error::Error>> {
    let image = player
        .render_offscreen_unified_hdr(FRAME_SIZE, FRAME_SIZE)
        .map_err(|error| io::Error::other(format!("{error:?}")))?;
    image::save_buffer(
        output.join(format!("{name}.png")),
        &image.rgba8,
        FRAME_SIZE,
        FRAME_SIZE,
        image::ColorType::Rgba8,
    )?;
    println!(
        "{}: {} draws, {} triangles",
        image.telemetry.backend, image.telemetry.draw_calls, image.telemetry.triangles
    );
    Ok(image)
}

fn changed(a: &UnifiedRenderFrameOutput, b: &UnifiedRenderFrameOutput) -> usize {
    a.rgba8
        .chunks_exact(4)
        .zip(b.rgba8.chunks_exact(4))
        .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(&a, &b)| a.abs_diff(b) > 2))
        .count()
}

fn print_groom_budget(player: &PlayerRuntime, counts: (usize, usize)) {
    let rendered = player
        .portable_personas()
        .instances()
        .values()
        .find_map(|instance| instance.authored_groom_rendered_curves());
    match rendered {
        Some(rendered) => println!(
            "Pinned source curves: {}, pinned roots: {}, rendered curves: {rendered}",
            counts.0, counts.1
        ),
        None => println!(
            "Pinned source curves: {}, pinned roots: {}",
            counts.0, counts.1
        ),
    }
}
