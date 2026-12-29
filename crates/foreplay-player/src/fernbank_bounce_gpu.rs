// SPDX-License-Identifier: MPL-2.0
//! Render a crease and read the production indirect term before tone mapping.
//! Readback is limited to this test. The player never copies this target.
use wgpu::*;

const FIXTURE: &str = r#"
struct Geometry { @location(0) albedo:vec4f, @builtin(frag_depth) z:f32 }
@fragment fn crease(v:FrameVertex)->Geometry {
    let x=v.pixel.x;
    // A floor meeting a red inclined surface. Shift the ramp forward to make
    // its emitting side face away, or put a black divider between the two.
    var z=0.5-max(x-32.,0.)/80.;
    if v.preview==1u && x>=32. {z=0.25;}
    if v.preview==2u && x>=29. && x<34. {return Geometry(vec4f(0.,0.,0.,1.),0.03);}
    let tint=select(vec3f(0.5),vec3f(1.,0.1,0.02),x>=32.);
    return Geometry(vec4f(tint,select(1.,0.,v.preview==3u)),z);
}
@fragment fn indirect(v:FrameVertex)->@location(0) vec4f {
    let xy=vec2i(v.pixel.xy);
    let result=screen_space_gtao_ssgi(xy,frame.size.xy,textureLoad(depth,xy,0),
                                      position(xy),vec3f(0.,0.,1.));
    return vec4f(result.rgb*24.,result.a);
}
"#;

#[test]
#[ignore = "requires a hardware graphics adapter"]
fn fernbank_bounce_gpu() {
    let instance = Instance::default();
    let adapter =
        pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default())).unwrap();
    eprintln!("{:?}", adapter.get_info());
    assert_ne!(adapter.get_info().device_type, DeviceType::Cpu);
    let (d, q) = pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap();
    let module = d.create_shader_module(ShaderModuleDescriptor {
        label: Some("Fernbank lighting fixture"),
        source: ShaderSource::Wgsl(
            format!("{}\n{FIXTURE}", include_str!("hyper_shade.wgsl")).into(),
        ),
    });
    let rgba = TextureFormat::Rgba8Unorm;
    let depth = TextureFormat::Depth32Float;
    let pipeline = |name: &str, write: bool| {
        d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some(name),
            layout: None,
            vertex: VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some(name),
                targets: &[Some(rgba.into())],
                compilation_options: Default::default(),
            }),
            depth_stencil: write.then_some(DepthStencilState {
                format: depth,
                depth_write_enabled: Some(true),
                depth_compare: Some(CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            primitive: Default::default(),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let crease = pipeline("crease", true);
    let indirect = pipeline("indirect", false);
    let composite = pipeline("fs", false);
    let texture = |format, extra| {
        d.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            dimension: TextureDimension::D2,
            format,
            mip_level_count: 1,
            sample_count: 1,
            usage: TextureUsages::RENDER_ATTACHMENT | extra,
            view_formats: &[],
        })
    };
    let view =
        |format| texture(format, TextureUsages::TEXTURE_BINDING).create_view(&Default::default());
    let (color, z, shadow) = (view(rgba), view(depth), view(depth));
    let result = texture(rgba, TextureUsages::COPY_SRC);
    let screen = result.create_view(&Default::default());
    let sampler = d.create_sampler(&SamplerDescriptor {
        compare: Some(CompareFunction::LessEqual),
        ..Default::default()
    });
    let buffer = |size, usage| {
        d.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let uniform = buffer(800, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let read = buffer(64 * 256, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
    let binding_for = |p: &RenderPipeline| {
        d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &p.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&color),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&z),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&shadow),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Sampler(&sampler),
                },
            ],
        })
    };
    let diagnostic = binding_for(&indirect);
    let full = binding_for(&composite);
    let render = |mode: u32, sun: f32, clear: f32, spatial: f32, full_pass: bool| {
        let (target, binding) = if full_pass {
            (&composite, &full)
        } else {
            (&indirect, &diagnostic)
        };
        let mut words = [0f32; 200];
        // Orthographic inverse camera and constant shadow-map lookup.
        words[0] = 1.;
        words[5] = 1.;
        words[10] = -2.;
        words[15] = 1.;
        words[30] = 0.5;
        words[31] = 1.;
        words[32..40].copy_from_slice(&[64., 64., 1. / 64., 1. / 64., 1., 1. / 64., 1., 1.]);
        words[40] = 1.;
        words[43] = spatial;
        words[176..179].copy_from_slice(&[-0.6, 0.48, 0.64]);
        words[180..183].fill(sun);
        q.write_buffer(&uniform, 0, bytemuck::cast_slice(&words));
        let mut enc = d.create_command_encoder(&Default::default());
        for (output, attachment, pipeline) in [
            (None, Some((&shadow, clear)), None),
            (Some(&color), Some((&z, 1.)), Some(&crease)),
            (Some(&screen), None, Some(target)),
        ] {
            let colors = [output.map(|view| RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })];
            let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                color_attachments: if output.is_some() { &colors } else { &[] },
                depth_stencil_attachment: attachment.map(|(view, level)| {
                    RenderPassDepthStencilAttachment {
                        view,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(level),
                            store: StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }
                }),
                ..Default::default()
            });
            if let Some(pipe) = pipeline {
                pass.set_pipeline(pipe);
                if attachment.is_none() {
                    pass.set_bind_group(0, binding, &[]);
                }
                let instance = if attachment.is_some() { mode } else { 0 };
                pass.draw(0..3, instance..instance + 1);
            }
        }
        enc.copy_texture_to_buffer(
            result.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &read,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: None,
                },
            },
            result.size(),
        );
        q.submit([enc.finish()]);
        let slice = read.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |r| tx.send(r).unwrap());
        d.poll(PollType::Wait {
            submission_index: None,
            timeout: Some(std::time::Duration::from_secs(30)),
        })
        .unwrap();
        rx.recv().unwrap().unwrap();
        let mut sum = [0u32; 4];
        {
            let bytes = slice.get_mapped_range().unwrap();
            for row in bytes.chunks_exact(256).skip(8).take(48) {
                for pixel in row[20 * 4..28 * 4].chunks_exact(4) {
                    for (c, v) in sum.iter_mut().zip(pixel) {
                        *c += u32::from(*v);
                    }
                }
            }
        }
        read.unmap();
        sum
    };
    let sample = |mode, sun, clear, spatial| render(mode, sun, clear, spatial, false);
    let direct = sample(0, 1., 1., 1.);
    let hidden = sample(2, 1., 1., 1.);
    let old = sample(1, 1., 1., 0.);
    let away = sample(1, 1., 1., 1.);
    eprintln!("lit {direct:?}, divider {hidden:?}, legacy back {old:?}, corrected back {away:?}");
    assert!(direct[0] > 1000 && direct[0] > 4 * direct[1] && direct[1] > direct[2]);
    assert_eq!(direct, sample(0, 1., 1., 1.));
    assert!(hidden[0] < direct[0] / 4);
    assert!(old[0] > 1000);
    assert_eq!(away[0], 0);
    assert_eq!(sample(3, 1., 1., 1.)[0], 0);
    assert_eq!(sample(0, 0., 1., 1.)[0], 0);
    assert_eq!(sample(0, 1., 0., 1.)[0], 0);

    // Run the player fragment entry point too. The same neutral floor should
    // lose the spurious red tint from the back-facing patch.
    let original = render(1, 1., 1., 0., true);
    let corrected = render(1, 1., 1., 1., true);
    eprintln!("composite legacy {original:?}, corrected {corrected:?}");
    assert!(corrected[0] > 0 && original[0] > corrected[0]);
}
