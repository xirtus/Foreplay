// SPDX-License-Identifier: GPL-3.0-only
use super::*;
use foreplay_render::temple_dispatch::{TempleProfile, TempleRenderer};
use std::time::Instant;
use wgpu::{BufferUsages, Features, QueryType};

pub(super) const PROFILES: [(&str, TempleProfile); 3] = [
    ("32", TempleProfile::Full),
    ("16", TempleProfile::Split),
    ("Ref", TempleProfile::Reference),
];

fn adapter(name: &str) -> Result<wgpu::Adapter> {
    let (backends, backend) = match name {
        "metal" => (wgpu::Backends::METAL, wgpu::Backend::Metal),
        "vulkan" => (wgpu::Backends::VULKAN, wgpu::Backend::Vulkan),
        _ => return Err(USAGE.into()),
    };
    if !wgpu::Instance::enabled_backend_features().contains(backends) {
        return Err(format!(
            "{name} backend unavailable in this build. On macOS enable vulkan-portability."
        )
        .into());
    }
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
        compatible_surface: None,
    }))?;
    let info = adapter.get_info();
    let limit = adapter.limits().max_compute_workgroup_storage_size;
    eprintln!(
        "{:?} {} {} {} ({limit} B)",
        info.backend, info.name, info.driver, info.driver_info
    );
    if info.backend != backend || matches!(info.device_type, wgpu::DeviceType::Cpu) {
        return Err("native GPU backend mismatch or software renderer".into());
    }
    Ok(adapter)
}

struct Runner {
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: TempleRenderer,
    staging: wgpu::Buffer,
    timestamps: Option<(wgpu::QuerySet, wgpu::Buffer)>,
}

struct Readback {
    rgba: Vec<u8>,
    audio: Vec<u8>,
    wall_ns: u64,
    gpu_ns: Option<u64>,
}

impl Runner {
    fn new(adapter: &wgpu::Adapter, profile: TempleProfile, frame: TempleFrame) -> Result<Self> {
        let limit = profile.workgroup_bytes();
        if limit > adapter.limits().max_compute_workgroup_storage_size {
            return Err(format!("{profile:?} requires a {limit}-byte workgroup").into());
        }
        let features = adapter.features() & Features::TIMESTAMP_QUERY;
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("Temple verifier"),
                required_features: features,
                required_limits: wgpu::Limits {
                    max_compute_workgroup_storage_size: limit,
                    ..Default::default()
                },
                ..Default::default()
            }))?;
        if device.limits().max_compute_workgroup_storage_size != limit {
            return Err("requested workgroup limit not enforced by device".into());
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let renderer =
            TempleRenderer::new(&device, profile, frame.width, frame.height, TEMPLE_SEED)?;
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Temple readback"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let timestamps = features.contains(Features::TIMESTAMP_QUERY).then(|| {
            let count = profile.pass_count() * 2;
            let query = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Temple compute time"),
                ty: QueryType::Timestamp,
                count,
            });
            let resolve = buffer(
                u64::from(count) * 8,
                BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
            );
            (query, resolve)
        });
        let staging = buffer(
            renderer.rgba().size()
                + renderer.audio().size()
                + timestamps.as_ref().map_or(0, |(_, b)| b.size()),
            BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        );
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.into());
        }
        Ok(Self {
            device,
            queue,
            renderer,
            staging,
            timestamps,
        })
    }

    fn capture(&self, frame: &TempleFrame) -> Result<Readback> {
        let Self {
            device,
            queue,
            renderer,
            staging,
            timestamps,
        } = self;
        let rgba_len = renderer.rgba().size();
        let audio_len = renderer.audio().size();
        let end = rgba_len + audio_len;
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode(
            queue,
            &mut encoder,
            frame,
            timestamps.as_ref().map(|(q, _)| q),
        )?;
        encoder.copy_buffer_to_buffer(renderer.rgba(), 0, staging, 0, rgba_len);
        encoder.copy_buffer_to_buffer(renderer.audio(), 0, staging, rgba_len, audio_len);
        if let Some((query, resolve)) = timestamps {
            encoder.resolve_query_set(query, 0..query.count(), resolve, 0);
            encoder.copy_buffer_to_buffer(resolve, 0, staging, end, resolve.size());
        }
        let commands = encoder.finish();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let start = Instant::now();
        queue.submit([commands]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device.poll(wgpu::PollType::wait_indefinitely())?;
        rx.recv()??;
        let wall_ns = start.elapsed().as_nanos() as u64;
        let data = slice.get_mapped_range()?;
        let gpu_ns = timestamps.as_ref().and_then(|_| {
            let values = &data[end as usize..];
            let start = u64::from_le_bytes(values[..8].try_into().ok()?);
            let stop = u64::from_le_bytes(values[values.len() - 8..].try_into().ok()?);
            let ns = (stop.checked_sub(start)? as f64 * f64::from(queue.get_timestamp_period()))
                .round() as u64;
            (ns > 0).then_some(ns)
        });
        let rgba = data[..rgba_len as usize].to_vec();
        let audio = data[rgba_len as usize..end as usize].to_vec();
        drop(data);
        staging.unmap();
        Ok(Readback {
            rgba,
            audio,
            wall_ns,
            gpu_ns,
        })
    }
}

fn median(values: &mut [u64]) -> u64 {
    values.sort_unstable();
    // Average the middle pair, rounding fractional nanoseconds down.
    values[(values.len() - 1) / 2].midpoint(values[values.len() / 2])
}

#[test]
fn timing_median_includes_both_central_samples() {
    let mut sweep: Vec<u64> = (1..=40).rev().map(|v| v * 10).collect();
    assert_eq!(median(&mut sweep), 205);
    assert_eq!(median(&mut [21, 10]), 15);
    assert_eq!(median(&mut [7, 9, 3]), 7);
    assert_eq!(median(&mut [u64::MAX, u64::MAX - 1]), u64::MAX - 1);
}

/// Change a single contiguous range for each dispatch. These captures do
/// not enter the fidelity or timing samples. Verify the initial frame again
/// after restoring the original scene.
fn bank_probes(runner: &Runner, frame: &TempleFrame, original: &Readback) -> Result<Value> {
    let reference = runner.renderer.profile() == TempleProfile::Reference;
    let source = if reference {
        pack_reference(TEMPLE_SEED)
    } else {
        pack_banks(TEMPLE_SEED).to_vec()
    };
    let alternative = probe_scene(reference);
    let upload = |words: &[u32]| -> Result<()> {
        if reference {
            runner.renderer.upload_reference(&runner.queue, words)?;
        } else {
            runner
                .renderer
                .upload_banks(&runner.queue, words.try_into()?)?;
        }
        Ok(())
    };
    let mut results = Vec::new();
    for spec in probe_plan(reference) {
        let mut changed = source.clone();
        changed[spec.words.clone()].copy_from_slice(&alternative[spec.words.clone()]);
        if changed == source {
            return Err(format!("{} has no input perturbation", spec.name).into());
        }
        upload(&changed)?;
        let probe = runner.capture(frame)?;
        compare::check_output(&probe.rgba, &probe.audio, frame.width, frame.height, 1)?;
        let changed_items = |a: &[u8], b: &[u8]| {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(x, y)| x != y)
                .count()
        };
        let pixels = changed_items(&probe.rgba, &original.rgba);
        let samples = changed_items(&probe.audio, &original.audio);
        let channels = probe
            .rgba
            .iter()
            .zip(&original.rgba)
            .enumerate()
            .filter(|(_, (x, y))| x != y)
            .fold(0u8, |mask, (i, _)| mask | (1 << (i % 4)));
        let mut record = spec.descriptor();
        record["changedPixels"] = json!(pixels);
        record["changedSamples"] = json!(samples);
        record["channels"] = json!(channels);
        record["rgbaHash"] = json!(sha256_hex(&probe.rgba));
        record["pcmHash"] = json!(sha256_hex(&probe.audio));
        results.push(record);
    }
    upload(&source)?;
    let restored = runner.capture(frame)?;
    if restored.rgba != original.rgba || restored.audio != original.audio {
        return Err("restored scene differs from original".into());
    }
    let probes = json!(results);
    compare::check_probes(reference, &probes, &original.rgba, &original.audio)?;
    Ok(probes)
}

/// Run the fixed-point control stream on a separate 16 KiB device profile.
/// No raster workload or timestamp sample includes this compute pass.
fn check_walk(runner: &Runner, bundle: &Bundle, name: &str, report: &mut Value) -> Result<()> {
    use wgpu::util::DeviceExt;
    let device = &runner.device;
    let expected = fs::read(bundle.dir.join("walk.expected"))?;
    let input = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Temple collision course"),
        contents: &fs::read(bundle.dir.join("walk.bin"))?,
        usage: BufferUsages::STORAGE,
    });
    let size = expected.len() as u64;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = buffer(BufferUsages::STORAGE | BufferUsages::COPY_SRC);
    let staging = buffer(BufferUsages::MAP_READ | BufferUsages::COPY_DST);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Temple locomotion"),
        source: wgpu::ShaderSource::Wgsl(walk_fixture::SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        module: &shader,
        layout: None,
        entry_point: Some("walk_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
    runner.queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    device.poll(wgpu::PollType::wait_indefinitely())?;
    rx.recv()??;
    let result = slice.get_mapped_range()?;
    if let Some(i) = expected.iter().zip(result.iter()).position(|(a, b)| a != b) {
        return Err(format!(
            "{name} movement mismatch on tick {}, field {}",
            i / 32 + 1,
            (i % 32) / 4
        )
        .into());
    }
    let file = format!("{name}.walk");
    fs::write(bundle.dir.join(&file), &*result)?;
    report["verifiedWalkTicks"] = json!(walk::TICKS);
    report["outputs"][file] = json!(sha256_hex(&result));
    report["deviceLimits"]["walk"] = json!(device.limits().max_compute_workgroup_storage_size);
    Ok(())
}

pub(super) fn run(bundle: &Bundle, name: &str) -> Result<()> {
    let path = bundle.dir.join(format!("{name}.json"));
    write_json(&path, &json!({"error":"incomplete"}))?;
    let adapter = adapter(name)?;
    let info = adapter.get_info();
    let mut report = json!({
        "backend":format!("{:?}",info.backend),
        "adapter":{"name":info.name,"driver":info.driver,"driverInfo":info.driver_info,
            "deviceType":format!("{:?}",info.device_type),"vendor":info.vendor,"device":info.device},
        "maxComputeWorkgroupStorageSize":adapter.limits().max_compute_workgroup_storage_size,
        "inputs":bundle.inputs, "outputs":{}, "deviceLimits":{}, "measurements":{},
    });
    for (suffix, profile) in PROFILES {
        let runner = Runner::new(&adapter, profile, bundle.frames[0])?;
        let first = runner.capture(&bundle.frames[0])?;
        let mut rgba = Vec::new();
        let mut audio = Vec::new();
        let mut wall = Vec::new();
        let mut gpu = Vec::new();
        for (i, frame) in bundle.frames.iter().enumerate() {
            let read = runner.capture(frame)?;
            if i == 0 && (first.rgba != read.rgba || first.audio != read.audio) {
                return Err(format!("{name} {profile:?}: nondeterministic warm-up replay").into());
            }
            rgba.extend_from_slice(&read.rgba);
            audio.extend_from_slice(&read.audio);
            wall.push(read.wall_ns);
            if let Some(time) = read.gpu_ns {
                gpu.push(time);
            }
        }
        let again = runner.capture(&bundle.frames[0])?;
        if first.rgba != again.rgba || first.audio != again.audio {
            return Err(format!("{name} {profile:?}: state leaked between frames").into());
        }
        for (ext, bytes) in [("rgba", &rgba), ("f32", &audio)] {
            let file = format!("{name}{suffix}.{ext}");
            fs::write(bundle.dir.join(&file), bytes)?;
            report["outputs"][&file] = json!(sha256_hex(bytes));
        }
        let gpu_ns = (gpu.len() == wall.len()).then(|| median(&mut gpu));
        report["measurements"][suffix] = json!({
            "frames": wall.len(), "sceneBytes": runner.renderer.scene_bytes(),
            "transientBytes": runner.renderer.transient_bytes(),
            "medianSubmitToMapNs": median(&mut wall), "medianGpuNs":gpu_ns,
            "repeatIdentical":true,
        });
        report["measurements"][suffix]["bankProbes"] =
            bank_probes(&runner, &bundle.frames[0], &first)?;
        if profile == TempleProfile::Split {
            check_walk(&runner, bundle, name, &mut report)?;
        }
        report["deviceLimits"][suffix] =
            json!(runner.device.limits().max_compute_workgroup_storage_size);
        println!("{name} {profile:?} {}", report["measurements"][suffix]);
    }
    write_json(&path, &report)
}

pub(super) fn preview(dir: &Path, name: &str, frame: TempleFrame, tick: u64) -> Result<()> {
    let adapter = adapter(name)?;
    let runner = Runner::new(&adapter, TempleProfile::Full, frame)?;
    let read = runner.capture(&frame)?;
    compare::check_output(&read.rgba, &read.audio, frame.width, frame.height, 1)?;
    let path = dir.join(format!("{name}-tick-{tick}.png"));
    image::save_buffer(
        &path,
        &read.rgba,
        frame.width,
        frame.height,
        image::ColorType::Rgba8,
    )?;
    println!("{}", path.display());
    Ok(())
}
