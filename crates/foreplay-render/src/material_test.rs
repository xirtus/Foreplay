//! Shared synchronous readback for 64-lane material shader parity tests.

/// Maximum storage buffers bound by [`dispatch`] (`fields`, `coords`, optional `params`, `output`).
/// Strictly within WebGPU core `Limits::default()` (`<= 8`).
pub(crate) const MATERIAL_TEST_MAX_STORAGE_BUFFERS: u32 = 4;

const _: () = assert!(MATERIAL_TEST_MAX_STORAGE_BUFFERS <= 8);

/// Errors returned by Idle-safe material test GPU readbacks.
#[derive(Debug)]
pub(crate) enum MaterialTestReadbackError {
    PollFailed(wgpu::PollError),
    BufferAsync(wgpu::BufferAsyncError),
    MapCancelled,
    MapRange(wgpu::MapRangeError),
    SizeMismatch { expected_bytes: usize, actual_bytes: usize },
}

impl std::fmt::Display for MaterialTestReadbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PollFailed(err) => write!(f, "material test readback poll failed: {err}"),
            Self::BufferAsync(err) => write!(f, "material test readback map_async failed: {err}"),
            Self::MapCancelled => f.write_str("material test readback channel closed"),
            Self::MapRange(err) => write!(f, "material test get_mapped_range failed: {err}"),
            Self::SizeMismatch { expected_bytes, actual_bytes } => write!(
                f,
                "material test readback size mismatch: expected {expected_bytes} B, got {actual_bytes} B"
            ),
        }
    }
}

impl std::error::Error for MaterialTestReadbackError {}

const MAP_STATE_PENDING: u8 = 0;
const MAP_STATE_COMPLETED: u8 = 1;
const MAP_STATE_ABANDONED: u8 = 2;

fn deliver_map_async_result(
    state: &std::sync::atomic::AtomicU8,
    tx: &std::sync::mpsc::Sender<Result<(), wgpu::BufferAsyncError>>,
    res: Result<(), wgpu::BufferAsyncError>,
    unmap: impl FnOnce(),
) {
    let prev = state.swap(MAP_STATE_COMPLETED, std::sync::atomic::Ordering::AcqRel);
    if prev == MAP_STATE_ABANDONED {
        if res.is_ok() {
            unmap();
        }
    } else {
        let _ = tx.send(res);
    }
}

fn abandon_or_drain_map(
    state: &std::sync::atomic::AtomicU8,
    rx: &std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
) -> Result<Result<(), wgpu::BufferAsyncError>, std::sync::mpsc::RecvError> {
    let prev = state.swap(MAP_STATE_ABANDONED, std::sync::atomic::Ordering::AcqRel);
    if prev == MAP_STATE_COMPLETED {
        rx.recv()
    } else {
        Err(std::sync::mpsc::RecvError)
    }
}

fn copy_pod_vec_from_bytes<T: bytemuck::Pod>(
    bytes: &[u8],
    count: usize,
) -> Result<Vec<T>, MaterialTestReadbackError> {
    let expected_bytes = count.checked_mul(size_of::<T>()).ok_or(
        MaterialTestReadbackError::SizeMismatch {
            expected_bytes: usize::MAX,
            actual_bytes: bytes.len(),
        },
    )?;
    if bytes.len() < expected_bytes {
        return Err(MaterialTestReadbackError::SizeMismatch {
            expected_bytes,
            actual_bytes: bytes.len(),
        });
    }
    let mut out = vec![T::zeroed(); count];
    bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&bytes[..expected_bytes]);
    Ok(out)
}

fn map_readback_pod_vec<T: bytemuck::Pod>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, MaterialTestReadbackError> {
    let expected_bytes = count.checked_mul(size_of::<T>()).ok_or(
        MaterialTestReadbackError::SizeMismatch {
            expected_bytes: usize::MAX,
            actual_bytes: buffer.size() as usize,
        },
    )?;
    let actual_bytes = buffer.size() as usize;
    if actual_bytes < expected_bytes {
        return Err(MaterialTestReadbackError::SizeMismatch {
            expected_bytes,
            actual_bytes,
        });
    }
    let slice = buffer.slice(0..expected_bytes as u64);
    let (tx, rx) = std::sync::mpsc::channel();
    let state = std::sync::Arc::new(std::sync::atomic::AtomicU8::new(MAP_STATE_PENDING));
    let state_cb = std::sync::Arc::clone(&state);
    let buf_cb = buffer.clone();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        deliver_map_async_result(&state_cb, &tx, res, || buf_cb.unmap());
    });
    let poll_res = device.poll(wgpu::PollType::wait_indefinitely());
    let recv_res = if poll_res.is_ok() {
        rx.recv()
    } else {
        abandon_or_drain_map(&state, &rx)
    };
    match recv_res {
        Ok(Ok(())) => {
            let res = match slice.get_mapped_range() {
                Ok(mapped) => {
                    let copied = copy_pod_vec_from_bytes::<T>(&mapped, count);
                    drop(mapped);
                    copied
                }
                Err(err) => Err(MaterialTestReadbackError::MapRange(err)),
            };
            buffer.unmap();
            res
        }
        Ok(Err(err)) => Err(MaterialTestReadbackError::BufferAsync(err)),
        Err(_) => match poll_res {
            Err(err) => Err(MaterialTestReadbackError::PollFailed(err)),
            Ok(_) => Err(MaterialTestReadbackError::MapCancelled),
        },
    }
}

pub(crate) fn dispatch_on_device(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &str,
    entry: &str,
    fields: &[u8],
    coords: &[u8],
    params: Option<(&[u8], wgpu::BufferUsages)>,
    count: usize,
    floats_per_sample: usize,
) -> Result<Vec<f32>, MaterialTestReadbackError> {
    use wgpu::util::DeviceExt;
    let total_floats = count.checked_mul(floats_per_sample).ok_or(
        MaterialTestReadbackError::SizeMismatch {
            expected_bytes: usize::MAX,
            actual_bytes: 0,
        },
    )?;
    if total_floats == 0 {
        return Ok(Vec::new());
    }
    let size = (total_floats * size_of::<f32>()) as u64;
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    let storage = wgpu::BufferUsages::STORAGE;
    let upload = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let fields = upload(fields, storage);
    let coords = upload(coords, storage);
    let params = params.map(|(bytes, usage)| upload(bytes, usage));
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let output = buffer(storage | wgpu::BufferUsages::COPY_SRC);
    let staging = buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let entries: Vec<_> = [&fields, &coords]
        .into_iter()
        .chain(params.as_ref())
        .chain([&output])
        .enumerate()
        .map(|(binding, buf)| wgpu::BindGroupEntry {
            binding: binding as u32,
            resource: buf.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
    queue.submit([encoder.finish()]);
    map_readback_pod_vec::<f32>(device, &staging, total_floats)
}

pub(crate) fn dispatch(
    source: &str,
    entry: &str,
    fields: &[u8],
    coords: &[u8],
    params: Option<(&[u8], wgpu::BufferUsages)>,
    count: usize,
    floats_per_sample: usize,
) -> Option<Vec<f32>> {
    let backend = crate::WgpuRenderDevice::new_or_fallback();
    let (Some(device), Some(queue)) = (backend.device(), backend.queue()) else {
        eprintln!("Skipping {entry} GPU parity: no hardware device");
        return None;
    };
    Some(
        dispatch_on_device(
            device,
            queue,
            source,
            entry,
            fields,
            coords,
            params,
            count,
            floats_per_sample,
        )
        .expect("material_test GPU readback"),
    )
}

/// Validate shader interfaces even on native builders without an adapter.
#[test]
#[cfg(not(target_arch = "wasm32"))]
fn material_workgroup_budgets() {
    use wgpu::naga::{
        AddressSpace,
        front::wgsl,
        proc::Layouter,
        valid::{Capabilities, ValidationFlags, Validator},
    };
    for (shader, capabilities, bytes) in [
        (
            crate::ntc::residency::TERRAIN_KAN_WGSL,
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            crate::ntc::residency::WORKGROUP_BYTES,
        ),
        (
            crate::ntc::KAN_DECODE_WGSL,
            Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            9120,
        ),
        (
            crate::console_magic::tmem::TERRAIN_WGSL,
            Capabilities::empty(),
            2048,
        ),
    ] {
        let module = wgsl::parse_str(shader).unwrap();
        Validator::new(ValidationFlags::all(), capabilities)
            .validate(&module)
            .unwrap();
        let mut layout = Layouter::default();
        layout.update(module.to_ctx()).unwrap();
        let used: u32 = module
            .global_variables
            .iter()
            .filter(|(_, var)| var.space == AddressSpace::WorkGroup)
            .map(|(_, var)| layout[var.ty].size)
            .sum();
        assert_eq!(used, bytes);
        assert!(used <= wgpu::Limits::default().max_compute_workgroup_storage_size);
        eprintln!(
            "{} uses {used} workgroup bytes",
            module.entry_points[0].name
        );
    }
}

#[test]
fn material_test_readback_atomic_self_unmap_and_alignment_guards() {
    use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

    // 1. Abandoned-then-late-Ok(()) self-unmaps exactly once.
    let state = AtomicU8::new(MAP_STATE_PENDING);
    let (tx, rx) = std::sync::mpsc::channel();
    let unmaps = AtomicUsize::new(0);
    assert!(abandon_or_drain_map(&state, &rx).is_err());
    deliver_map_async_result(&state, &tx, Ok(()), || {
        unmaps.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(unmaps.load(Ordering::Relaxed), 1);

    // 2. Abandoned-then-late-Err(_) does NOT unmap.
    let state = AtomicU8::new(MAP_STATE_PENDING);
    let (tx, rx) = std::sync::mpsc::channel();
    let unmaps = AtomicUsize::new(0);
    assert!(abandon_or_drain_map(&state, &rx).is_err());
    deliver_map_async_result(&state, &tx, Err(wgpu::BufferAsyncError), || {
        unmaps.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(unmaps.load(Ordering::Relaxed), 0);

    // 3. Callback-wins-before-abandon drains via rx without self-unmapping.
    let state = AtomicU8::new(MAP_STATE_PENDING);
    let (tx, rx) = std::sync::mpsc::channel();
    let unmaps = AtomicUsize::new(0);
    deliver_map_async_result(&state, &tx, Ok(()), || {
        unmaps.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(unmaps.load(Ordering::Relaxed), 0);
    assert!(matches!(abandon_or_drain_map(&state, &rx), Ok(Ok(()))));

    // 4. Alignment-safe Pod copy on unaligned &[u8] + size mismatch guard.
    let raw_vals: [f32; 4] = [1.25, -2.5, 3.75, 4.0];
    let mut unaligned = vec![0x55u8];
    unaligned.extend_from_slice(bytemuck::cast_slice(&raw_vals));
    let decoded: Vec<f32> = copy_pod_vec_from_bytes(&unaligned[1..], 4).expect("unaligned");
    assert_eq!(decoded, raw_vals);
    assert!(matches!(
        copy_pod_vec_from_bytes::<f32>(&unaligned[1..9], 4),
        Err(MaterialTestReadbackError::SizeMismatch { .. })
    ));
}

#[test]
fn material_test_strict_default_limits_dispatch_and_non_finite_guard() {
    const WGSL_SANITIZE: &str = r#"
@group(0) @binding(0) var<storage, read> fields: array<f32>;
@group(0) @binding(1) var<storage, read> coords: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;

fn mt_is_finite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7F800000u) != 0x7F800000u;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&out_buf)) { return; }
    let a = fields[i];
    let b = coords[i];
    let sum = a + b;
    out_buf[i] = select(0.0, sum, mt_is_finite(a) && mt_is_finite(b) && mt_is_finite(sum));
}
"#;
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    })) else {
        return;
    };
    let limits = wgpu::Limits::default();
    assert_eq!(limits.max_storage_buffers_per_shader_stage, 8);
    let Ok((device, queue)) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("material_test_strict_default"),
        required_features: wgpu::Features::empty(),
        required_limits: limits,
        ..Default::default()
    })) else {
        return;
    };

    let fields = [1.0f32, 2.0, f32::NAN, f32::INFINITY];
    let coords = [0.5f32, -0.25, 1.0, 2.0];
    let out = dispatch_on_device(
        &device,
        &queue,
        WGSL_SANITIZE,
        "main",
        bytemuck::cast_slice(&fields),
        bytemuck::cast_slice(&coords),
        None,
        fields.len(),
        1,
    )
    .expect("strict default dispatch");
    assert_eq!(out.len(), 4);
    assert!(out.iter().all(|v| v.is_finite()));
    assert_eq!(out, vec![1.5, 1.75, 0.0, 0.0]);
}
