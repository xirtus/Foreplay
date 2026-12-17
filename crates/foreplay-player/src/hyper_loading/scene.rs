// SPDX-License-Identifier: MPL-2.0
//! Mirrors the instance groups of AHyperLoadingSimulationEnvironment
//! (HyperLoadingSimulationEnvironment.cpp) and the built-in model in
//! SHyperLoadingScene::Construct (HyperLoadingSceneView.cpp).
use super::*;
use crate::hyper_draw::precache::{Bank, Stage as Key};
use crate::showcase_draw::warmup::checked;

use bevy_math::{Mat4, Vec3, proj};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, TAU};
use std::ops::Range;
use wgpu::{util::DeviceExt, *};

struct Pass {
    pipeline: RenderPipeline,
    group: BindGroup,
}
pub(super) struct Stage {
    params: Buffer,
    data: Buffer,
    solid: Pass,
    vapor: Pass,
    sky: Pass,
    stone: Range<u32>,
    glints: Range<u32>,
    crystal: Range<u32>,
    depth: Option<([u32; 2], TextureView)>,
    actor: Option<crate::hyper_actor::HyperActor>,
}
type Instance = [f32; 16];
// The four unused homogeneous elements carry semantic metadata. Positions
// have already been converted to metres. Unit cube axes are still per cm.
fn row(m: Mat4, kind: f32) -> Instance {
    let mut r = m.to_cols_array();
    for i in [0, 4, 8] {
        for n in &mut r[i..i + 3] {
            *n *= 100.;
        }
    }
    r[3] = kind;
    r
}
fn prism() -> Vec<Instance> {
    let mut all = Vec::with_capacity(88);
    let mut edge = |a: Vec3, b: Vec3, w: f32| {
        let dir = b - a;
        let u = dir.normalize().any_orthonormal_vector();
        let v = dir.normalize().cross(u);
        let m = Mat4::from_cols(
            (dir * 0.01).extend(0.),
            (u * w * 0.01).extend(0.),
            (v * w * 0.01).extend(0.),
            ((a + b) * 0.5).extend(1.),
        );
        all.push(row(m, 7.))
    };
    let radial = |a: f32, r: f32| Vec3::new(a.sin() * r, 0., -a.cos() * r);
    for (radius, height, angle, thick) in [(0.8, 1.5, 0., 0.012), (0.4, 0.85, FRAC_PI_4, 0.007)] {
        for i in 0..4 {
            let a = i as f32 * FRAC_PI_2 + angle;
            let p = radial(a, radius);
            for h in [height, -height] {
                edge(p, Vec3::Y * h, thick);
            }
            edge(p, radial(a + FRAC_PI_2, radius), 0.006);
        }
    }
    for i in 0..64 {
        edge(
            radial(i as f32 * TAU / 64., 1.45),
            radial((i + 1) as f32 * TAU / 64., 1.45),
            0.005,
        );
    }
    all
}

pub(crate) fn compile(d: &Device, fmt: TextureFormat, bank: &mut Bank) -> Result<(), String> {
    let shader = checked(d, || d.create_shader_module(include_wgsl!("room.wgsl")))?;
    bank.compile(d, &[Key::Horizon, Key::Solids, Key::Vapor], |key| {
        let (vs, fs, translucent, sky) = match key {
            Key::Horizon => ("vs_sky", "sky", false, true),
            Key::Solids => ("vs_solid", "matter", false, false),
            Key::Vapor => ("vs_glow", "glow", true, false),
            _ => unreachable!(),
        };
        let instance = [Some(VertexBufferLayout {
            array_stride: 64,
            step_mode: VertexStepMode::Instance,
            attributes: &vertex_attr_array![0=>Float32x4,1=>Float32x4,2=>Float32x4,3=>Float32x4],
        })];
        d.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Loading studio"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some(vs),
                buffers: if sky { &[] } else { &instance },
                compilation_options: Default::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some(fs),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: fmt,
                    blend: translucent.then_some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: Default::default(),
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(!translucent && !sky),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        })
    })
}
impl Stage {
    pub(super) fn new(d: &Device, bank: &Bank, game: &Campaign) -> Result<Self, String> {
        let mut solids = Vec::new();
        let mut particles = Vec::new();
        let mut grid = Vec::new();
        let mut counts = [0; 6];
        // The two groups use the same material. Keep their distinct tint.
        let shard = game
            .placements
            .iter()
            .filter(|p| p.materials == [14014])
            .fold(std::collections::BTreeMap::new(), |mut c, p| {
                *c.entry(p.node).or_insert(0) += 1;
                c
            })
            .into_iter()
            .find(|p| p.1 == 200)
            .ok_or("Missing fragment layer")?
            .0;
        for p in &game.placements {
            let [id @ 14011..=14016] = p.materials[..] else {
                return Err("Unbound loading room material".into());
            };
            counts[(id - 14011) as usize] += 1;
            match id {
                14011 => grid.push(row(p.matrix, 1.)),
                14012 => solids.push(row(p.matrix, 2.)),
                14013 => particles.push(row(p.matrix, 3.)),
                14014 => particles.push(row(p.matrix, if p.node == shard { 5. } else { 4. })),
                // A camera-relative horizon replaces the enclosing sky sphere.
                14015 => {}
                _ => solids.push(row(p.matrix, 6.)),
            }
        }
        if counts != [2834, 1, 16, 4200, 1, 960] {
            return Err("Incomplete preview room".into());
        }
        particles.sort_by(|a, b| a[3].total_cmp(&b[3]));
        let stone = 0..solids.len() as u32;
        solids.extend(grid);
        solids.extend(particles);
        let glints = stone.end..solids.len() as u32;
        solids.extend(prism());
        let crystal = glints.end..solids.len() as u32;
        let data = d.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("Preview primitives"),
            contents: bytemuck::cast_slice(&solids),
            usage: BufferUsages::VERTEX,
        });
        let params = d.create_buffer(&BufferDescriptor {
            label: Some("Preview camera"),
            size: 52 * 4,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let make = |key| {
            let pipeline = bank.get(key);
            let group = d.create_bind_group(&BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[BindGroupEntry {
                    binding: 0,
                    resource: params.as_entire_binding(),
                }],
            });
            Pass { pipeline, group }
        };
        let sky = make(Key::Horizon);
        let solid = make(Key::Solids);
        let vapor = make(Key::Vapor);
        Ok(Self {
            params,
            data,
            solid,
            vapor,
            sky,
            stone,
            glints,
            crystal,
            depth: None,
            actor: None,
        })
    }
    pub(super) fn actor(
        &mut self,
        device: &(Device, Queue, TextureFormat),
        config: &Options,
    ) -> Result<(), String> {
        let (d, q, fmt) = device;
        if self.actor.is_none() {
            self.actor = Some(crate::hyper_actor::HyperActor::new(
                d,
                q,
                *fmt,
                1,
                &config.archive,
                &config.root,
            )?)
        }
        Ok(())
    }
    pub(super) fn draw(
        &mut self,
        d: &Device,
        q: &Queue,
        t: &Texture,
        preview: &Room,
        definition: &Overview,
    ) -> Result<(), String> {
        let size = [t.width(), t.height()];
        if size.contains(&0) {
            return Ok(());
        }
        if self.depth.as_ref().is_none_or(|x| x.0 != size) {
            self.depth = Some((
                size,
                d.create_texture(&TextureDescriptor {
                    label: Some("Preview depth"),
                    size: t.size(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::Depth32Float,
                    usage: TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default()),
            ));
        }
        let (eye, forward, side, fov) = preview.camera(definition);
        let up = side.cross(forward).normalize();
        let basis = Mat4::from_cols(
            side.extend(0.),
            up.extend(0.),
            (-forward).extend(0.),
            bevy_math::Vec4::W,
        )
        .transpose();
        // The model viewer inspects a tall object. Retain its cone on the
        // short side so the tips stay on-screen in landscape and portrait.
        let aspect_inverse = size[1] as f32 / size[0] as f32;
        let span = if preview.mode == Some(Presentation::Model) {
            aspect_inverse.max(1.)
        } else {
            aspect_inverse.max(0.5)
        };
        let vertical = 2. * ((fov.to_radians() * 0.5).tan() * span).atan();
        let rot =
            proj::perspective(vertical, size[0] as f32 / size[1] as f32, 0.045, 2200.) * basis;
        let clip = rot * Mat4::from_translation(-eye);
        let mut bytes = [0.; 52];
        bytes[..16].copy_from_slice(&clip.to_cols_array());
        bytes[16..32].copy_from_slice(&rot.inverse().to_cols_array());
        bytes[32..36].copy_from_slice(
            &eye.extend(
                if preview.reduced || preview.mode == Some(Presentation::Artwork) {
                    0.
                } else {
                    preview.time()
                },
            )
            .to_array(),
        );
        bytes[36..40].copy_from_slice(&side.extend(1. / size[0] as f32).to_array());
        bytes[40..44].copy_from_slice(&up.extend(1. / size[1] as f32).to_array());
        let model = preview.mode == Some(Presentation::Model);
        bytes[44..48].copy_from_slice(&[
            if model { 1. } else { 0. },
            if t.format().is_srgb() { 1. } else { 0. },
            (vertical * 0.5).tan() * 2. / size[1] as f32,
            0.,
        ]);
        if let Some(game) = &preview.visitor {
            bytes[48..].copy_from_slice(&game.player.position.extend(1.).to_array());
            let actor = self.actor.as_mut().ok_or("Preview character is missing")?;
            use crate::hyper_actor::ActorMode;
            actor.sun(Vec3::new(-0.28, 0.75, -0.62).normalize());
            let v = game.player.velocity;
            actor.mode(match game.player.mode {
                Mode::Airborne if v.y > 0. => ActorMode::Jump,
                Mode::Airborne => ActorMode::Fall,
                _ => ActorMode::Ground,
            });
            actor.prepare_player(
                q,
                clip,
                eye,
                game,
                v.with_y(0.).length(),
                preview.time() as f64,
            );
        }
        if !bytes.iter().all(|v| v.is_finite()) {
            return Err("Invalid preview camera".into());
        }
        q.write_buffer(&self.params, 0, bytemuck::cast_slice(&bytes));
        let target = t.create_view(&Default::default());
        let mut encoder = d.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
                label: Some("Preview"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::BLACK),
                        store: StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                    view: &self.depth.as_ref().unwrap().1,
                    depth_ops: Some(Operations {
                        load: LoadOp::Clear(1.),
                        store: StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.sky.pipeline);
            pass.set_bind_group(0, &self.sky.group, &[]);
            pass.draw(0..3, 0..1);
            if preview.mode != Some(Presentation::Minimal) {
                pass.set_vertex_buffer(0, self.data.slice(..));
                if !model {
                    pass.set_pipeline(&self.solid.pipeline);
                    pass.set_bind_group(0, &self.solid.group, &[]);
                    pass.draw(0..36, self.stone.clone());
                    if preview.visitor.is_some() {
                        self.actor.as_ref().unwrap().draw(&mut pass);
                    }
                }
                pass.set_vertex_buffer(0, self.data.slice(..));
                pass.set_pipeline(&self.vapor.pipeline);
                pass.set_bind_group(0, &self.vapor.group, &[]);
                pass.draw(
                    0..6,
                    if model {
                        self.crystal.clone()
                    } else {
                        self.glints.clone()
                    },
                );
            }
        }
        q.submit([encoder.finish()]);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn fallback_shells_and_ring() {
        let p = super::prism();
        assert_eq!(p.len(), 2 * 4 * 3 + 64);
        for edge in p {
            assert!(edge.iter().all(|v| v.is_finite()) && edge[3] == 7.);
        }
    }
}
