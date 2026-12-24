//! Shared synchronous readback for 64-lane material shader parity tests.
pub(crate) fn dispatch(
    source: &str,
    entry: &str,
    fields: &[u8],
    coords: &[u8],
    params: Option<(&[u8], wgpu::BufferUsages)>,
    count: usize,
    floats_per_sample: usize,
) -> Option<Vec<f32>> {
    use wgpu::util::DeviceExt;
    let backend = crate::WgpuRenderDevice::new_or_fallback();
    let (Some(device), Some(queue)) = (backend.device(), backend.queue()) else {
        eprintln!("Skipping {entry} GPU parity: no hardware device");
        return None;
    };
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
    let size = (count * floats_per_sample * size_of::<f32>()) as u64;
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
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = slice.get_mapped_range().unwrap();
    Some(bytemuck::cast_slice(&data).to_vec())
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
