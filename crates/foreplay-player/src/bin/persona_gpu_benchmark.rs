// SPDX-License-Identifier: MPL-2.0
//! Profile an authored Persona through PlayerRuntime and the unified GPU scene renderer.

use std::{collections::BTreeMap, error::Error, fs, path::Path, time::Instant};

use foreplay_ir::{IrScene, IrValue, NodeId};
use foreplay_player::{
    portable_persona::PortablePersonaScene,
    runtime::{PlayerRuntime, create_ir_node},
};
use serde_json::{Value, json};

const SIMULATION_HZ: f32 = 120.0;

fn stage_studio(scene: &mut IrScene) -> Result<(), Box<dyn Error>> {
    if scene
        .nodes
        .values()
        .any(|node| node.class_name == "Camera3D")
    {
        return Ok(());
    }
    let first = scene
        .nodes
        .keys()
        .map(|id| id.index)
        .max()
        .unwrap_or(0)
        .checked_add(1)
        .ok_or("scene has no available node ID for the studio staging")?;
    let mut nodes = [
        (
            "Tissue studio camera",
            "Camera3D",
            BTreeMap::from([
                ("position".into(), IrValue::Vec3([-1.0, 1.42, 3.3])),
                ("target".into(), IrValue::Vec3([0.0, 0.9, 0.0])),
                ("fov".into(), IrValue::F64(32.0)),
            ]),
        ),
        (
            "Studio floor",
            "MeshInstance3D",
            BTreeMap::from([
                ("position".into(), IrValue::Vec3([0.0, -0.04, 0.0])),
                ("scale".into(), IrValue::Vec3([12.0, 0.08, 12.0])),
                (
                    "albedo_color".into(),
                    IrValue::Color([0.13, 0.18, 0.21, 1.0]),
                ),
            ]),
        ),
        (
            "Studio key",
            "DirectionalLight3D",
            BTreeMap::from([
                ("direction".into(), IrValue::Vec3([0.45, -0.7, -0.65])),
                ("light_color".into(), IrValue::Color([1.0, 0.95, 0.88, 1.0])),
                ("light_energy".into(), IrValue::F64(2.2)),
            ]),
        ),
        (
            "Studio fill",
            "DirectionalLight3D",
            BTreeMap::from([
                ("direction".into(), IrValue::Vec3([-0.75, -0.35, -0.3])),
                ("light_color".into(), IrValue::Color([0.74, 0.84, 1.0, 1.0])),
                ("light_energy".into(), IrValue::F64(0.7)),
                ("shadow_enabled".into(), IrValue::Bool(false)),
            ]),
        ),
    ];
    for (offset, (label, class, properties)) in nodes.iter_mut().enumerate() {
        let id = first
            .checked_add(offset as u32)
            .and_then(|index| NodeId::new(index, 1))
            .ok_or("scene has no available node ID for the studio staging")?;
        let mut node = create_ir_node(id, *label, *class);
        node.properties = std::mem::take(properties);
        scene.nodes.insert(id, node);
    }
    Ok(())
}

fn stats(samples: &[f64]) -> Value {
    let mut ordered = samples.to_vec();
    ordered.sort_by(f64::total_cmp);
    let quantile = |fraction: f64| ordered[((ordered.len() - 1) as f64 * fraction).ceil() as usize];
    json!({"median_ms": quantile(0.5), "p95_ms": quantile(0.95), "max_ms": quantile(1.0)})
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [scene_arg, output_arg, width, height, warmup, frames, mode] = args.as_slice() else {
        return Err("usage: persona_gpu_benchmark SCENE.fscn NEW_OUTPUT_DIR WIDTH HEIGHT WARMUP_FRAMES TIMED_FRAMES spring|auto|paired|reverse".into());
    };
    let scene_path = Path::new(scene_arg);
    let output = Path::new(output_arg);
    let (width, height): (u32, u32) = (width.parse()?, height.parse()?);
    let (warmup, frames): (u32, u32) = (warmup.parse()?, frames.parse()?);
    let total = warmup.checked_add(frames).ok_or("too many frames")?;
    if width == 0 || height == 0 || warmup == 0 || frames == 0 {
        return Err("frame size and both frame counts must be positive".into());
    }
    let modes: &[_] = match mode.as_str() {
        "spring" => &["spring"],
        "auto" => &["auto"],
        "paired" => &["spring", "auto"],
        "reverse" => &["auto", "spring"],
        _ => return Err("select spring, auto, paired, or reverse".into()),
    };
    let mut scene = IrScene::from_fscn_str(&fs::read_to_string(scene_path)?)?;
    stage_studio(&mut scene)?;
    fs::create_dir(output)?;
    let mut results = BTreeMap::new();
    for &variant in modes {
        let mut staged = scene.clone();
        for actor in staged
            .nodes
            .values_mut()
            .filter(|node| node.properties.contains_key("persona_document"))
        {
            actor.properties.insert(
                "persona_tissue_quality".into(),
                IrValue::String(variant.into()),
            );
        }
        let personas = PortablePersonaScene::load(scene_path, &staged)?;
        if personas.instances().is_empty() {
            return Err("the scene must contain a pinned Persona".into());
        }
        let mut runtime = PlayerRuntime::new(staged);
        runtime.set_portable_personas(personas);
        let mut samples = Vec::new();
        let mut totals = Vec::new();
        let mut timelines = Vec::new();
        let mut steps = Vec::new();
        let mut render_wall = Vec::new();
        let mut commands: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        let mut close_up_frames = 0;
        let mut fully_blended_close_up_frames = 0;
        for frame in 0..total {
            let start = Instant::now();
            runtime.step_frame(1.0 / SIMULATION_HZ);
            let cpu_ms = start.elapsed().as_secs_f64() * 1000.0;
            let start = Instant::now();
            let profile = runtime.profile_offscreen_unified(width, height)?;
            let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
            if frame < warmup {
                continue;
            }
            let statuses: Vec<_> = runtime
                .portable_personas()
                .instances()
                .values()
                .filter_map(|instance| instance.tissue_quality())
                .collect();
            close_up_frames +=
                usize::from(statuses.iter().any(|status| status.simulating_close_up));
            fully_blended_close_up_frames +=
                usize::from(statuses.iter().any(|status| status.close_up_weight == 1.0));
            let mut time_by_command = BTreeMap::new();
            for command in &profile.commands {
                time_by_command.insert(command.name, command.elapsed_ms);
                commands
                    .entry(command.name)
                    .or_default()
                    .push(command.elapsed_ms);
            }
            let gpu_ms = profile
                .commands
                .iter()
                .map(|command| command.elapsed_ms)
                .sum();
            totals.push(gpu_ms);
            timelines.push(profile.gpu_timeline_span_ms);
            steps.push(cpu_ms);
            render_wall.push(wall_ms);
            samples.push(json!({
                "frame": frame,
                "device_timestamp_total_ms": gpu_ms,
                "device_timeline_span_ms": profile.gpu_timeline_span_ms,
                "device_timestamp_commands_ms": time_by_command,
                "simulation_cpu_ms": cpu_ms,
                "render_and_timing_readback_wall_ms": wall_ms,
                "adapter": profile.frame.telemetry.adapter_name,
                "backend": profile.frame.telemetry.backend,
                "draw_calls": profile.frame.telemetry.draw_calls,
                "triangles": profile.frame.telemetry.triangles,
                "active_lights": profile.frame.active_lights,
            }));
        }
        let capture = runtime.render_offscreen_unified_hdr(width, height)?;
        image::save_buffer(
            output.join(format!("{variant}.png")),
            &capture.rgba8,
            width,
            height,
            image::ColorType::Rgba8,
        )?;
        results.insert(variant, json!({
            "device_timestamp_total": stats(&totals),
                "device_timeline_span": stats(&timelines),
            "device_timestamp_commands": commands.into_iter().map(|(name, samples)| (name, stats(&samples))).collect::<BTreeMap<_, _>>(),
            "simulation_cpu": stats(&steps),
            "render_and_timing_readback_wall": stats(&render_wall),
            "close_up_frames": close_up_frames,
            "fully_blended_close_up_frames": fully_blended_close_up_frames,
            "samples": samples,
        }));
    }
    fs::write(
        output.join("timings.json"),
        serde_json::to_vec_pretty(&json!({
            "schema": "foreplay.persona.gpu-benchmark/1",
            "source_scene": scene_path.file_name(),
            "resolution": [width, height],
            "warmup_frames": warmup,
            "measured_frames": frames,
            "simulation_hz": SIMULATION_HZ,
            "order": modes,
            "gpu_scope": "Encoder sum excludes separate helper submissions, CPU and presentation. Geometry-to-tonemap device span additionally includes intervening GPU commands and idle gaps. No pixel readback in timed frames.",
            "results": results,
        }))?,
    )?;
    if modes.len() == 2 && results["auto"]["close_up_frames"] == 0 {
        return Err("the auto pass did not enter close-up quality; its receipts cannot support a spring/cage comparison".into());
    }
    println!("{}", output.join("timings.json").display());
    Ok(())
}
