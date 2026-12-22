// SPDX-License-Identifier: MPL-2.0
//! Draw only for the optional Wayfarer journey. No permanent particle heap,
//! asset textures or per-frame staging allocation. Alpha is left intact
//! because optics use the scene attachment for surface information.
use bevy_math::{Mat4, Vec3};
use foreplay_player::hyper::session::Campaign;
use wgpu::*;

pub(super) struct Wisps {
    pipeline: RenderPipeline,
    params: Buffer,
    group: BindGroup,
    count: u32,
}
impl Wisps {
    pub(super) fn new(d: &Device, format: TextureFormat) -> Self {
        let shader = d.create_shader_module(include_wgsl!("hyper_wisp.wgsl"));
        let pipeline = d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Wayfarer motes"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState {
                        color: BlendComponent {
                            src_factor: BlendFactor::One,
                            dst_factor: BlendFactor::One,
                            operation: BlendOperation::Add,
                        },
                        alpha: BlendComponent::REPLACE,
                    }),
                    write_mask: ColorWrites::COLOR,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: MultisampleState {
                count: super::SAMPLES,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });
        let params = d.create_buffer(&BufferDescriptor {
            label: Some("Wayfarer clocks"),
            size: 44 * 4,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = d.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[BindGroupEntry {
                binding: 0,
                resource: params.as_entire_binding(),
            }],
        });
        Self {
            pipeline,
            params,
            group,
            count: 0,
        }
    }
    pub(super) fn prepare(&mut self, q: &Queue, game: &Campaign, clip: Mat4, eye: Vec3) {
        self.count = 0;
        let Some(info) = game.play.wayfarer() else {
            return;
        };
        if game.player.first_person {
            return;
        }
        let mut data = [0.; 44];
        for (i, s) in info.spells.iter().enumerate() {
            if s.cooldown == 0 {
                continue;
            }
            let elapsed = f32::from(s.recharge.saturating_sub(s.cooldown)) / 120.;
            let remaining = if s.duration == 0 {
                1.25 - elapsed
            } else {
                f32::from(s.active) / 120.
            };
            if remaining <= 0. {
                continue;
            }
            data[28 + i * 4] = elapsed;
            data[29 + i * 4] = (elapsed * 15.).min(1.)
                * (remaining * 2.).min(1.)
                * (0.39 + 0.56 * (-4. * elapsed).exp());
            self.count = 48 * (i as u32 + 1);
        }
        if self.count == 0 {
            return;
        }
        data[..16].copy_from_slice(&clip.to_cols_array());
        data[16..19].copy_from_slice(&game.player.position.to_array());
        data[20..23].copy_from_slice(&eye.to_array());
        data[24..27].copy_from_slice(&game.player.velocity.clamp_length_max(10.).to_array());
        q.write_buffer(&self.params, 0, bytemuck::cast_slice(&data));
    }
    pub(super) fn draw(&self, p: &mut RenderPass<'_>) {
        if self.count > 0 {
            p.set_pipeline(&self.pipeline);
            p.set_bind_group(0, &self.group, &[]);
            p.draw(0..36, 0..self.count);
        }
    }
}
