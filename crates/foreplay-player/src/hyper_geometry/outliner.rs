// SPDX-License-Identifier: MPL-2.0
//! Mirrors PP_MI_Outliner and BP_Outliner_World_Actor. Render only enabled,
//! camera-visible original meshes, with optional scene-depth rejection.
//! Preparation retains pipelines. Only coverage storage changes on resize.
use super::*;
use foreplay_player::hyper::session::Campaign;
struct Pass {
    pipeline: RenderPipeline,
    group: BindGroup,
}
pub(crate) struct Outliner {
    uniform: Buffer,
    stamp: [Pass; 2],
    sprite: [Pass; 3],
    edge: Pass,
    mask: TextureView,
    size: [u32; 2],
}
use crate::hyper_draw::precache::{Bank, Stage as Key};
use crate::showcase_draw::warmup::checked;
pub(crate) fn compile(d: &Device, format: TextureFormat, bank: &mut Bank) -> Result<(), String> {
    use Key::*;
    let shader = checked(d, || d.create_shader_module(include_wgsl!("outliner.wgsl")))?;
    let build = |depth: Option<CompareFunction>| {
        let mark = depth.is_some();
        let buffers = [Some(VertexBufferLayout {
            array_stride: 32,
            step_mode: VertexStepMode::Vertex,
            attributes: &vertex_attr_array![0=>Float32x3],
        })];
        d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Outline pass"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some(if mark { "shape" } else { "plane" }),
                compilation_options: Default::default(),
                buffers: if mark { &buffers } else { &[] },
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some(if mark { "stamp" } else { "edge" }),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: if mark {
                        TextureFormat::Rgba8Unorm
                    } else {
                        format
                    },
                    blend: (!mark).then_some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth.map(|compare| DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(compare),
                stencil: Default::default(),
                bias: DepthBiasState {
                    constant: -3,
                    slope_scale: -1.,
                    clamp: 0.,
                },
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };
    let card = |test, stamp| {
        d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Attached paper sprite"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("sprite"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some(if stamp { "paper_stamp" } else { "paper" }),
                compilation_options: Default::default(),
                targets: &[Some(if stamp {
                    TextureFormat::Rgba8Unorm.into()
                } else {
                    format.into()
                })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(!stamp),
                depth_compare: Some(test),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    };

    bank.compile(
        d,
        &[ShapeAll, ShapeDepth, Edge, PaperAll, PaperDepth, Paper],
        |key| match key {
            ShapeAll => build(Some(CompareFunction::Always)),
            ShapeDepth => build(Some(CompareFunction::LessEqual)),
            Edge => build(None),
            PaperAll => card(CompareFunction::Always, true),
            PaperDepth => card(CompareFunction::LessEqual, true),
            Paper => card(CompareFunction::LessEqual, false),
            _ => unreachable!(),
        },
    )
}
impl Outliner {
    #[cfg(test)]
    pub(crate) fn dimensions(&self) -> [u32; 2] {
        self.size
    }
    pub(crate) fn icon(
        d: &Device,
        q: &Queue,
        archive: &Path,
        game: &Campaign,
        format: TextureFormat,
    ) -> Result<Option<TextureView>, String> {
        if game.outline_sprites().next().is_none() {
            return Ok(None);
        }
        let icon = picture(&bytes(&archive.join("motion/outliner.fpt"), 262160)?)?;
        if icon.dimensions() != (256, 256) {
            return Err("Unexpected gallery sprite size".into());
        }
        Ok(Some(upload(d, q, icon, !format.is_srgb())))
    }
    fn new(d: &Device, bank: &Bank, size: [u32; 2], icon: &TextureView) -> Self {
        let uniform = d.create_buffer(&BufferDescriptor {
            label: Some("Outline bindings"),
            size: 480,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mask = d
            .create_texture(&TextureDescriptor {
                label: Some("Outline coverage"),
                size: Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING | TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let build = |key| {
            let mark = key != Key::Edge;
            let pipeline = bank.get(key);
            let group = d.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[BindGroupEntry {
                    binding: if mark { 0 } else { 1 },
                    resource: if mark {
                        uniform.as_entire_binding()
                    } else {
                        BindingResource::TextureView(&mask)
                    },
                }],
            });
            Pass { pipeline, group }
        };
        let filter = d.create_sampler(&SamplerDescriptor {
            min_filter: FilterMode::Linear,
            mag_filter: FilterMode::Linear,
            mipmap_filter: MipmapFilterMode::Linear,
            ..Default::default()
        });
        let card = |key| {
            let pipeline = bank.get(key);
            let group = d.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: uniform.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(icon),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(&filter),
                    },
                ],
            });
            Pass { pipeline, group }
        };
        Self {
            sprite: [card(Key::PaperAll), card(Key::PaperDepth), card(Key::Paper)],
            stamp: [build(Key::ShapeAll), build(Key::ShapeDepth)],
            edge: build(Key::Edge),
            uniform,
            mask,
            size,
        }
    }
}
impl HyperGeometry {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn outline(
        &self,
        cache: &mut Option<Outliner>,
        icon: Option<&TextureView>,
        d: &Device,
        q: &Queue,
        encoder: &mut CommandEncoder,
        bank: &Bank,
        size: [u32; 2],
        scene: &crate::hyper_light::Targets,
        clip: Mat4,
        game: &Campaign,
    ) {
        let Some(icon) = icon else { return };
        let (depth, width) = game.outline_style();
        let view = Frustum::new(clip);
        let mut selected = [0; 3];
        let mut rows = [[0f32; 20]; 6];
        let mut count = 0;
        for (index, color) in game.outlines().take(3) {
            let Some((at, asset)) = self.by_index.get(index).copied().flatten() else {
                continue;
            };
            if !view.contains(self.placements[at].1) {
                continue;
            }
            selected[count] = asset;
            let row = &mut rows[count];
            row[..16].copy_from_slice(&(clip * game.placements[index].matrix).to_cols_array());
            row[16..19].copy_from_slice(&color);
            row[19] = width.min(1.);
            count += 1;
        }
        let mut cards = 0;
        for (m, tint) in game.outline_sprites().take(3) {
            let origin = m.w_axis.truncate();
            let half = Vec3::splat(1.);
            if !view.contains(Bounds::from_limits(origin - half, origin + half))
                || (clip * m.w_axis).w > 85.
            {
                continue;
            }
            let row = &mut rows[3 + cards];
            row[..16].copy_from_slice(&(clip * m).to_cols_array());
            row[16..19].copy_from_slice(&tint);
            row[19] = width.min(1.);
            cards += 1;
        }
        if count == 0 && cards == 0 {
            return;
        }
        if cache.as_ref().is_some_and(|o| o.size != size) {
            *cache = None
        }
        let state = cache.get_or_insert_with(|| Outliner::new(d, bank, size, icon));
        q.write_buffer(&state.uniform, 0, bytemuck::cast_slice(&rows));
        if cards > 0 {
            let draw = &state.sprite[2];
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Gallery graphics"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &scene.color,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &scene.depth,
                    depth_ops: Some(Operations {
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&draw.pipeline);
            pass.set_bind_group(0, &draw.group, &[]);
            pass.draw(0..6, 3..3 + cards as u32);
        }
        let stamp = &state.stamp[depth as usize];
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Gallery ID silhouettes"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &state.mask,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::TRANSPARENT),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &scene.depth,
                    depth_ops: None,
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            if cards > 0 {
                let draw = &state.sprite[depth as usize];
                pass.set_pipeline(&draw.pipeline);
                pass.set_bind_group(0, &draw.group, &[]);
                pass.draw(0..6, 3..3 + cards as u32);
            }
            pass.set_pipeline(&stamp.pipeline);
            pass.set_bind_group(0, &stamp.group, &[]);
            for (i, &asset) in selected[..count].iter().enumerate() {
                let mesh = &self.meshes[asset];
                pass.set_vertex_buffer(0, mesh.vertex.slice(..));
                pass.set_index_buffer(mesh.index.slice(..), IndexFormat::Uint32);
                for section in &mesh.sections {
                    pass.draw_indexed(section.range.clone(), 0, i as u32..i as u32 + 1);
                }
            }
        }
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Gallery contour"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &scene.color,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&state.edge.pipeline);
        pass.set_bind_group(0, &state.edge.group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[test]
#[ignore = "requires supplied Hyper project and hardware GPU"]
fn mounted_outliner_color_and_depth() -> Result<(), String> {
    use crate::hyper_draw::{Lens, Renderer, pixels, target};
    use foreplay_player::hyper::{Project, session::Command};
    use std::{env, path::PathBuf};
    let path = PathBuf::from(env::var_os("FOREPLAY_HYPER_ARCHIVE").ok_or("Missing project")?);
    let root = PathBuf::from(env::var_os("FOREPLAY_HYPER_ROOT").ok_or("Missing source")?);
    let project = Project::mount(&path)?;
    let mut game = Campaign::open(&path, &project, project.showcase, Some("5634"))?;
    let controls = game.outline_controls().collect::<Vec<_>>();
    let adapter = pollster::block_on(Instance::default().request_adapter(&Default::default()))
        .map_err(|e| e.to_string())?;
    let (d, q) = pollster::block_on(adapter.request_device(&Default::default()))
        .map_err(|e| e.to_string())?;
    let mut r = Renderer::new(&d, &q, TextureFormat::Rgba8Unorm, &path, &root, &game)?;
    let frame = target(&d, 960, 540);
    let focus = controls[1].1;
    r.lens = Some(Lens {
        eye: focus + Vec3::new(6., 1.4, -1.74),
        focus,
        fov: 64.,
        time: 0.,
        hour: 15.,
    });
    let image = |r: &mut Renderer, game: &Campaign, name: &str| -> Result<Vec<u8>, String> {
        r.draw(&d, &q, &frame, game, 3., true, false, |_| {})?;
        let bytes = pixels(&d, &q, &frame)?;
        if let Some(dir) = env::var_os("FOREPLAY_TEST_OUTLINES") {
            image::save_buffer(
                PathBuf::from(dir).join(format!("{name}.png")),
                &bytes,
                960,
                540,
                image::ColorType::Rgba8,
            )
            .map_err(|e| e.to_string())?;
        }
        Ok(bytes)
    };
    let mut off = Campaign::open(&path, &project, project.showcase, Some("5634"))?;
    for &(p, _, _) in &controls {
        // Position the test capsule on a clear approach. All edges still
        // go through the same 120 Hz overlap path as interactive play.
        let pos = p + Vec3::Z * 0.50;
        game.player.position = pos.with_y(game.floor.floor(pos.x, pos.z, p.y - 0.7));
        game.step(Command::default())?;
        off.step(Command::default())?;
    }
    assert_eq!(game.outlines().count(), 3);
    assert!(!game.outline_style().0);
    let original = image(&mut r, &off, "base")?;
    let through = image(&mut r, &game, "through")?;
    let changed = |a: &[u8], b: &[u8]| {
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(a, b)| {
                a[..3]
                    .iter()
                    .zip(b[..3].iter())
                    .any(|(x, y)| x.abs_diff(*y) > 20)
            })
            .count()
    };
    let count = changed(&through, &original);
    eprintln!("overlay pixels {count}");
    assert!(count > 150);
    let pos = game.player.position;
    game.player.position += Vec3::Z;
    game.step(Command::default())?;
    game.player.position = pos;
    game.step(Command::default())?;
    assert!(game.outline_style().0);
    let front = image(&mut r, &game, "depth")?;
    let diff = changed(&through, &front);
    eprintln!("depth-filtered difference {diff}");
    // This view looks through the gallery wall. Depth-tested marks must
    // disappear. A second camera inside the gallery must retain the edges.
    assert!(diff > 150 && changed(&front, &original) < diff / 2);
    let lens = r.lens.as_mut().unwrap();
    lens.eye = focus + Vec3::new(4.15, 1., -1.19);
    lens.fov = 74.;
    let unlit = image(&mut r, &off, "unlit")?;
    let lit = image(&mut r, &game, "lit")?;
    let count = changed(&lit, &unlit);
    eprintln!("visible edge pixels {count}");
    assert!(count > 150);
    let focus = game.outline_sprites().next().unwrap().0.w_axis.truncate();
    let normal = game
        .outline_sprites()
        .next()
        .unwrap()
        .0
        .y_axis
        .truncate()
        .normalize();
    let lens = r.lens.as_mut().unwrap();
    lens.eye = focus + normal * 4.;
    lens.focus = focus;
    let _ = image(&mut r, &game, "sprites")?;
    let ready = r.preparation();
    let pipeline = r.bank.get(Key::Paper);
    let resized = target(&d, 640, 360);
    r.draw(&d, &q, &resized, &game, 3., true, false, |_| {})?;
    let _ = pixels(&d, &q, &resized)?;
    assert_eq!(r.preparation(), ready);
    assert_eq!(r.bank.get(Key::Paper), pipeline);
    assert_eq!(r.outline_cache_size(), Some([640, 360]));
    Ok(())
}
