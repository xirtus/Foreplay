// SPDX-License-Identifier: MPL-2.0
//! Hardware regression for spatial instance cooking and device-local preparation.
//! cargo test --release -p foreplay-render --test hyper_residency -- --ignored --nocapture

use bevy_math::{Mat4, Quat, Vec3};
use foreplay_core::city_rules::{Address, Instance, InstanceMap, Prototype};
use foreplay_core::scene_residency::{CookedScene, Handling, LoadingGate, Policy, Variant};
use std::ops::Range;
use wgpu::util::DeviceExt;

type Gate = LoadingGate<Variant, wgpu::RenderPipeline, wgpu::Error>;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SIZE: wgpu::Extent3d = wgpu::Extent3d {
    width: 512,
    height: 384,
    depth_or_array_layers: 1,
};
const SHADER: &str = r#"
struct Output {
    @builtin(position) pos:vec4f,
    @location(0) color:vec3f,
}
@vertex fn tree(@builtin(vertex_index) n:u32, @location(0) a:vec4f,
    @location(1) b:vec4f, @location(2) c:vec4f, @location(3) attrib:vec4u) -> Output {
    // Asymmetric crown, bough and trunk within the local unit cube.
    let pts=array<vec2f,9>(
        vec2f(-.10,-.49),vec2f(.10,-.49),vec2f(.01,.18),
        vec2f(-.50,-.25),vec2f(.48,-.25),vec2f(.22,.34),
        vec2f(-.32,.01),vec2f(.42,.01),vec2f(.13,.50));
    let p=vec4f(pts[n],0.,1.);
    let rgb=unpack4x8unorm(attrib.x).rgb;
    return Output(vec4f(dot(a,p)/16.,dot(b,p)/12.,.5+dot(c,p)/32.,1.),
        select(rgb,vec3f(.53,.32,.21),n<3u));
}
@fragment fn base(i:Output)->@location(0) vec4f {return vec4f(i.color,1.);}
@fragment fn autumn(i:Output)->@location(0) vec4f {return vec4f(i.color.grb,1.);}
"#;

fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    v: Variant,
    broken: bool,
) -> Result<wgpu::RenderPipeline, wgpu::Error> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let p=device.create_render_pipeline(&wgpu::RenderPipelineDescriptor{
        label:Some("Seasonal grove"),layout:None,
        vertex:wgpu::VertexState{module,entry_point:Some("tree"),
            buffers:&[Some(wgpu::VertexBufferLayout{array_stride:64,step_mode:wgpu::VertexStepMode::Instance,
                attributes:&wgpu::vertex_attr_array![0=>Float32x4,1=>Float32x4,2=>Float32x4,3=>Uint32x4]})],
            compilation_options:Default::default()},
        fragment:Some(wgpu::FragmentState{module,entry_point:Some(if broken {"missing_entry"}else if v.pipeline==0{"base"}else{"autumn"}),
            targets:&[Some(FORMAT.into())],compilation_options:Default::default()}),
        primitive:wgpu::PrimitiveState{cull_mode:Some(wgpu::Face::Back),
            front_face:if v.mirrored{wgpu::FrontFace::Cw}else{wgpu::FrontFace::Ccw},..Default::default()},
        depth_stencil:None,multisample:Default::default(),multiview_mask:None,cache:None,
    });
    match pollster::block_on(scope.pop()) {
        Some(e) => Err(e),
        None => Ok(p),
    }
}

fn render(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    gate: &Gate,
    records: &[[u32; 16]],
    draws: &[(Variant, Range<u32>)],
) -> Vec<u8> {
    assert!(gate.progress().can_enter());
    let data = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(records),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: SIZE,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let read = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(SIZE.width * SIZE.height * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_vertex_buffer(0, data.slice(..));
        for (v, range) in draws {
            pass.set_pipeline(gate.resolve(v, &Variant { pipeline: 0, ..*v }).unwrap());
            pass.draw(0..9, range.clone());
        }
    }
    enc.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &read,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(SIZE.width * 4),
                rows_per_image: Some(SIZE.height),
            },
        },
        SIZE,
    );
    queue.submit(Some(enc.finish()));
    let slice = read.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(15)),
        })
        .unwrap();
    rx.recv().unwrap().unwrap();
    let pixels = slice.get_mapped_range().unwrap().to_vec();
    read.unmap();
    pixels
}

fn fixture(i: u32) -> Instance {
    let x = (i % 32) as f32 - 15.5;
    let y = (i / 32) as f32 - 11.5;
    Instance {
        id: u64::from(i) + (1 << 40),
        address: Address {
            lot: 1,
            building: None,
            floor: 0,
            tags: u64::from(i % 101 == 0),
        },
        prototype: Prototype {
            mesh: 4,
            material: 3,
            layer: 0,
            lod: 1,
        },
        center: Vec3::new(x, y, y),
        rotation: Quat::from_rotation_z((i % 7) as f32 * 0.031 - 0.08),
        size: Vec3::new(
            0.64 + (i % 5) as f32 * 0.05,
            0.83 + (i % 3) as f32 * 0.035,
            0.4,
        ),
        color: 0x00309121 + (i % 80) * 256,
    }
}

#[test]
#[ignore = "requires hardware wgpu adapter with render target readback"]
fn cooked_grove_matches_individual_draws_and_warmup_recovers() {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("hardware adapter required");
    let info = adapter.get_info();
    assert_ne!(info.device_type, wgpu::DeviceType::Cpu);
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let mut gate = Gate::default();
    let mut map = InstanceMap::default();
    let trees: Vec<_> = (0..768).map(fixture).collect();
    map.rebuild(8., trees.iter().copied(), &[]).unwrap();
    let variant = |p: &Instance| Variant {
        pipeline: p.id >> 1 & 1,
        mirrored: p.id & 1 == 1,
    };
    let scene = CookedScene::build(
        &map,
        Policy {
            min_count: 2,
            max_count: 64,
            protected: 1,
        },
        |p| (variant(p), Handling::Static),
    )
    .unwrap();
    let draws: Vec<_> = scene
        .draws
        .iter()
        .map(|d| (d.variant, d.instances.clone()))
        .collect();
    assert!(draws.len() < trees.len() / 8);
    for (v, _) in &draws {
        gate.request(*v, v.pipeline == 0);
    }
    assert_eq!(gate.progress().required.pending, 2);
    assert_eq!(gate.progress().optional.pending, 2);
    let bad = Variant {
        pipeline: 0,
        mirrored: true,
    };
    assert_eq!(
        gate.prepare(2, |v| pipeline(&device, &module, *v, *v == bad)),
        2
    );
    assert!(gate.error(&bad).is_some());
    assert!(!gate.progress().can_enter());
    let failures = gate.progress().required.failed;
    assert_eq!(failures, 1);
    let retries = usize::from(gate.retry(&bad));
    assert_eq!(retries, 1);
    let create = |v: &Variant| pipeline(&device, &module, *v, false);
    assert_eq!(gate.prepare(1, create), 1);
    assert_eq!(gate.progress().optional.pending, 2);
    let cold = render(&device, &queue, &gate, &scene.records, &draws);
    assert_eq!(gate.prepare(8, create), 2);
    assert_eq!(gate.prepare(8, |_| panic!("recompiled warm PSO")), 0);
    let warm = render(&device, &queue, &gate, &scene.records, &draws);

    // Independent CPU transform path, input order, no page grouping.
    let mut raw = Vec::new();
    let mut single = Vec::new();
    for (i, p) in trees.iter().enumerate() {
        let v = variant(p);
        let mut size = p.size;
        if v.mirrored {
            size.x *= -1.;
        }
        let mut record = Mat4::from_scale_rotation_translation(size, p.rotation, p.center)
            .transpose()
            .to_cols_array()
            .map(f32::to_bits);
        record[12..].copy_from_slice(&[
            p.color,
            p.id as u32,
            (p.id >> 32) as u32,
            u32::from(v.mirrored),
        ]);
        raw.push(record);
        single.push((v, i as u32..i as u32 + 1));
    }
    let reference = render(&device, &queue, &gate, &raw, &single);
    let mismatch = |pixels: &[u8]| {
        reference
            .chunks_exact(4)
            .zip(pixels.chunks_exact(4))
            .filter(|(a, b)| a != b)
            .count()
    };
    let covered = reference.chunks_exact(4).filter(|p| p[3] == 255).count();
    let wrong: Vec<_> = draws
        .iter()
        .map(|(v, r)| {
            (
                Variant {
                    mirrored: false,
                    ..*v
                },
                r.clone(),
            )
        })
        .collect();
    let culled = render(&device, &queue, &gate, &scene.records, &wrong);
    // Every 16x16 plot must contain an opaque silhouette, including mirrors.
    let mut coverage = [0u32; 768];
    for (i, p) in reference.chunks_exact(4).enumerate() {
        let x = i % SIZE.width as usize;
        let y = i / SIZE.width as usize;
        coverage[(y / 16) * 32 + x / 16] += u32::from(p[3] == 255);
    }
    let min_plot = *coverage.iter().min().unwrap();
    assert!(min_plot > 32);
    assert!(covered > 30000);
    assert!(mismatch(&cold) > 10000);
    assert!(mismatch(&culled) > 10000);
    assert_eq!(mismatch(&warm), 0);
    let hash = warm.iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    println!(
        r#"{{"backend":"{:?}","device":"{:?}","width":{},"height":{},"individual":{},"instanced":{},"covered":{},"warm_delta":{},"fallback_delta":{},"wrong_winding_delta":{},"rgba_fnv1a":"{hash:016x}","min_plot":{min_plot},"validation_failures":{failures},"retries":{retries},"required_ready":{},"optional_ready":{}}}"#,
        info.backend,
        info.device_type,
        SIZE.width,
        SIZE.height,
        single.len(),
        draws.len(),
        covered,
        mismatch(&warm),
        mismatch(&cold),
        mismatch(&culled),
        gate.progress().required.ready,
        gate.progress().optional.ready
    );
}
