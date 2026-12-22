//! Check Bank 3 before interpolation, normal reconstruction, or tone mapping.
use super::super::{GEOMETRY_WGSL, TempleFrame, pack_banks};
use crate::ntc::{f16_bits_to_f32, f32_to_f16_bits};
use wgpu::util::DeviceExt;

const W: usize = 64;
const H: usize = 32;
const N: usize = W * H;
const WAVES: std::ops::Range<usize> = 3584..3584 + N;

// Call the production staging function, including its final workgroup barrier.
// Only the readback path is test-specific.
const PROBE: &str = r#"
@group(0) @binding(2) var<storage, read_write> probe: array<vec2f,2048>;
@compute @workgroup_size(TILE_SIZE,TILE_SIZE)
fn read_ocean(@builtin(local_invocation_index) lane:u32) {
    stage_geometry(lane);
    for(var i=lane; i<2048u; i+=LANES) {
        probe[i]=unpack2x16float(ocean[i]);
    }
}
"#;

fn check_transform(spectrum: &[u32], time: f32, samples: &[[f32; 2]]) {
    assert_eq!(spectrum.len(), N);
    assert_eq!(samples.len(), N);
    let modes: Vec<_> = spectrum
        .iter()
        .enumerate()
        .map(|(i, &word)| {
            let x = i % W;
            let y = i / W;
            let k = (x.min(W - x) as f64).hypot(y.min(H - y) as f64);
            let (s, c) = (f64::from(time) * (9.81 * 0.52 * k).sqrt()).sin_cos();
            let a = f64::from(f16_bits_to_f32(word as u16));
            let b = f64::from(f16_bits_to_f32((word >> 16) as u16));
            (a * c - b * s, a * s + b * c)
        })
        .collect();
    // Parseval for an unnormalized inverse DFT: mean |height|² = sum |H|².
    let power: f64 = modes
        .iter()
        .enumerate()
        .map(|(i, &(a, b))| {
            let (c, d) = modes[((H - i / W) % H) * W + (W - i % W) % W];
            (a + c).powi(2) + (b - d).powi(2)
        })
        .sum();
    assert!(power.is_finite() && power > 0.0);
    let roots: [_; W] =
        std::array::from_fn(|i| (std::f64::consts::TAU * i as f64 / W as f64).sin_cos());
    let mut error = 0.0;
    let mut peak = 0.0_f64;
    let mut leakage = 0.0_f64;
    let mut measured = 0.0;
    for (i, &[re, im]) in samples.iter().enumerate() {
        assert!(re.is_finite() && im.is_finite(), "nonfinite sample {i}");
        let (x, y) = (i % W, i / W);
        // Direct f64 Fourier sum. Pairing a mode with its conjugate doubles
        // its real contribution, so this oracle needs no mirrored addresses,
        // butterflies, or transpose. Both axes use the same table of roots.
        let expected: f64 = modes
            .iter()
            .enumerate()
            .map(|(j, &(a, b))| {
                let (s, c) = roots[((j % W) * x + (W / H) * (j / W) * y) % W];
                2.0 * (a * c - b * s)
            })
            .sum();
        let delta = f64::from(re) - expected;
        error += delta * delta;
        peak = peak.max(delta.abs());
        leakage = leakage.max(f64::from(im).abs());
        measured += f64::from(re).powi(2) + f64::from(im).powi(2);
    }
    let rmse = (error / (N as f64 * power)).sqrt();
    let peak = peak / power.sqrt();
    let leakage = leakage / power.sqrt();
    let drift = (measured / (N as f64 * power) - 1.0).abs();
    eprintln!(
        "t={time} relative RMS={rmse:e} peak/RMS={peak:e} imaginary/RMS={leakage:e} energy drift={drift:e}"
    );
    // One fp16 round at initialization and eleven rounds in the two axes.
    // Scale errors to signal RMS so that zeros and small waves stay testable.
    assert!(rmse <= 0.003 && peak <= 0.012 && leakage <= 0.004 && drift <= 0.004);
}

#[test]
#[ignore = "requires a native wgpu adapter with 16 KiB workgroup storage"]
fn stockham_matches_direct_inverse_dft() {
    use wgpu::BufferUsages as Usage;
    let instance =
        wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let info = adapter.get_info();
    eprintln!("Ocean probe on {} {:?}", info.name, info.backend);
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(format!("{GEOMETRY_WGSL}\n{PROBE}").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("read_ocean"),
        compilation_options: wgpu::PipelineCompilationOptions {
            // Mirrors production. stage_geometry initializes all entries.
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    });
    let bytes = size_of::<[[f32; 2]; N]>() as u64;
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(Usage::STORAGE | Usage::COPY_SRC);
    let read = buffer(Usage::COPY_DST | Usage::MAP_READ);
    let upload = |contents: &[u8], usage| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    let run = |banks: &[u32], time: f32| {
        let scene = upload(bytemuck::cast_slice(banks), Usage::STORAGE);
        let frame = upload(
            bytemuck::bytes_of(&TempleFrame {
                time,
                ..Default::default()
            }),
            Usage::UNIFORM,
        );
        let entries =
            [(0, &scene), (1, &frame), (2, &out)].map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            });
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
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &read, 0, bytes);
        queue.submit([encoder.finish()]);
        read.slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        {
            let data = read.slice(..).get_mapped_range().unwrap();
            check_transform(&banks[WAVES], time, bytemuck::cast_slice(&data));
        }
        read.unmap();
    };
    let mut banks = pack_banks(0xc0a5_7a11);
    run(&banks, 0.0);
    run(&banks, 7.125);
    // Isolate phase, sign and axis order with asymmetrical traveling waves,
    // then exercise the self-conjugate DC and Nyquist bins in the same tile.
    let waves = &mut banks[WAVES];
    waves.fill(0);
    for (x, y, re, im) in [
        (11, 5, 0.25, -0.5),
        (42, 29, -0.375, 0.125),
        (0, 0, 0.125, 0.25),
        (32, 0, -0.125, 0.5),
        (0, 16, 0.0625, 0.125),
        (32, 16, 0.375, -0.25),
    ] {
        waves[y * W + x] = u32::from(f32_to_f16_bits(re)) | (u32::from(f32_to_f16_bits(im)) << 16);
    }
    run(&banks, 1.375);
}
