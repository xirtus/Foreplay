// SPDX-License-Identifier: MPL-2.0
//! Project the mounted text in the scene depth pass. Mirrors the alignment
//! conventions of UTextRenderComponent in Engine/Private/Components/TextRenderComponent.cpp.
//! Glyphs come from the player's local Geist font, never an upstream font atlas.
use crate::hyper_geometry::visibility::{Bounds, Frustum};
use bevy_math::{Mat4, Vec3};
use foreplay_ir::{IrScene, IrValue};
use foreplay_player::hyper::world_sign_matrix;
use serde::Deserialize;
use std::ops::Range;
use wgpu::{util::DeviceExt, *};

use foreplay_player::hyper::session::Campaign;
#[path = "hyper_signs/live.rs"]
mod live;
use live::{Meters, Selector};
#[derive(Clone, Deserialize)]
struct Field {
    #[serde(default)]
    reach: f32,
    text: String,
    size: f32,
    alignment: String,
    vertical: String,
    chain: serde_json::Value,
}
#[derive(Clone)]
struct Label {
    node: Option<foreplay_ir::NodeId>,
    variant: Option<Selector>,
    field: Field,
    model: Mat4,
}
fn labels(scene: &IrScene) -> Result<Vec<Label>, String> {
    let mut result = Vec::new();
    for node in scene.nodes.values() {
        if matches!(node.properties.get("hidden"), Some(IrValue::Bool(true))) {
            continue;
        }
        let Some(IrValue::String(text)) = node.properties.get("fields") else {
            continue;
        };
        if !text.contains("\"RenderedSigns\"") {
            continue;
        }
        #[derive(Deserialize)]
        struct Fields {
            #[serde(rename = "RenderedSigns")]
            signs: Vec<Field>,
        }
        let parsed: Fields = serde_json::from_str(text).map_err(|e| format!("sign fields: {e}"))?;
        let parent = node
            .parent
            .and_then(|i| scene.nodes.get(&i))
            .ok_or("sign without mounted level")?;
        for field in parsed.signs {
            if field.text.len() > 2048
                || !(0.0..=1_000_000.).contains(&field.reach)
                || result.len() >= 4096
                || !(0.001..=100000.).contains(&field.size)
            {
                return Err("invalid sign bounds".into());
            }
            let model = world_sign_matrix(parent, &field.chain)?;
            if !model.is_finite() {
                return Err("invalid sign transform".into());
            }
            result.push(Label {
                node: Some(node.id),
                variant: None,
                field,
                model,
            });
        }
    }
    Ok(result)
}

struct Span {
    variant: Option<Selector>,
    vertices: Range<u32>,
    bounds: Bounds,
    location: Vec3,
    reach: f32,
}
struct Atlas {
    spans: Vec<Span>,
    vertices: Vec<[f32; 6]>,
    pixels: Vec<u8>,
    size: [u32; 2],
}

fn build(labels: &[Label]) -> Result<Atlas, String> {
    let ctx = egui::Context::default();
    let mut fonts = egui::FontDefinitions::default();
    let family = egui::FontFamily::Proportional;
    fonts.font_data.insert(
        "Signs".into(),
        egui::FontData::from_static(include_bytes!("../assets/geist/Geist-SemiBold.ttf")).into(),
    );
    fonts
        .families
        .get_mut(&family)
        .unwrap()
        .insert(0, "Signs".into());
    ctx.set_fonts(fonts);
    let mut vertices = Vec::new();
    let mut overflow = false;
    let mut spans = Vec::with_capacity(labels.len());
    // Keep atlas UVs in texels until all rows have been laid out. Font atlas
    // height is allowed to grow as glyphs are introduced during the pass.
    let mut out = ctx.run_ui(Default::default(), |ui| {
        vertices.clear();
        spans.clear();
        for Label {
            field,
            model,
            variant,
            ..
        } in labels
        {
            let start = vertices.len();
            let text = field.text.replace("<br>", "\n").replace('\r', "");
            let galley = ui.painter().layout_no_wrap(
                text,
                egui::FontId::proportional(56.),
                egui::Color32::WHITE,
            );
            let scale = field.size / 56.;
            let y0 = match field.vertical.as_str() {
                "EVRTA_TextBottom" => galley.size().y,
                "EVRTA_TextCenter" => galley.size().y * 0.5,
                _ => 0.,
            };
            let front = model.transform_vector3(Vec3::X);
            for row in &galley.rows {
                let x0 = match field.alignment.as_str() {
                    "EHTA_Center" => row.size.x * 0.5,
                    "EHTA_Right" => row.size.x,
                    _ => 0.,
                };
                let mesh = &row.visuals.mesh;
                if vertices.len() + mesh.indices.len() > 1_200_000 {
                    overflow = true;
                    return;
                }
                for tri in mesh.indices.chunks_exact(3) {
                    let point = |index: u32| {
                        let v = mesh.vertices[index as usize];
                        // Text runs toward local -Y. Descenders point down -Z.
                        let local = Vec3::new(
                            0.25,
                            (x0 - v.pos.x) * scale,
                            (y0 - v.pos.y - row.pos.y) * scale,
                        );
                        (model.transform_point3(local), v.uv)
                    };
                    let mut corners = [point(tri[0]), point(tri[1]), point(tri[2])];
                    let normal = (corners[1].0 - corners[0].0).cross(corners[2].0 - corners[0].0);
                    if normal.dot(front) < 0. {
                        corners.swap(1, 2);
                    }
                    for (pos, uv) in corners {
                        vertices.push([
                            pos.x,
                            pos.y,
                            pos.z,
                            uv.x,
                            uv.y,
                            variant.map_or(0., Selector::slot),
                        ]);
                    }
                }
            }
            let mut min = Vec3::splat(f32::INFINITY);
            let mut max = -min;
            for v in &vertices[start..] {
                let p = Vec3::new(v[0], v[1], v[2]);
                min = min.min(p);
                max = max.max(p);
            }
            if start != vertices.len() {
                spans.push(Span {
                    variant: *variant,
                    vertices: start as u32..vertices.len() as u32,
                    bounds: Bounds::from_limits(min, max),
                    location: model.w_axis.truncate(),
                    reach: field.reach,
                });
            }
        }
    });
    out.textures_delta.clear();
    if overflow {
        return Err("sign atlas budget".into());
    }
    let img = ctx.fonts(|fonts| fonts.image());
    let size = img.size.map(|n| n as u32);
    if vertices.iter().any(|v| {
        v.iter().any(|c| !c.is_finite())
            || v[3] < 0.
            || v[4] < 0.
            || v[3] > size[0] as f32
            || v[4] > size[1] as f32
    }) {
        return Err("invalid sign vertex".into());
    }
    let pixels = img.pixels.iter().map(|p| p.a()).collect();
    Ok(Atlas {
        spans,
        vertices,
        pixels,
        size,
    })
}

pub(crate) struct Signs {
    meters: Meters,
    pass: RenderPipeline,
    frame: BindGroup,
    clip: Buffer,
    vertices: Buffer,
    spans: Vec<Span>,
    visible: Vec<Range<u32>>,
}
impl Signs {
    pub(crate) fn new(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        game: &Campaign,
        profile: foreplay_player::asset_profile::AssetProfile,
    ) -> Result<Self, String> {
        let displays = game.proximity_displays();
        let mut labels = labels(&game.world.scene)?;
        let meters = Meters::bind(game, &mut labels)?;
        let count = labels.len();
        if let Some(displays) = displays {
            let mut extra = vec![];
            for sign in &mut labels {
                if let Some((slot, d)) = displays
                    .iter()
                    .enumerate()
                    .find(|(_, d)| sign.node == Some(d.actor))
                {
                    sign.variant = Some(Selector::Distance(slot, 0));
                    for (i, text) in d.labels.iter().enumerate() {
                        let mut variant = sign.clone();
                        variant.variant = Some(Selector::Distance(slot, i as u8 + 1));
                        variant.field.text = text.clone();
                        extra.push(variant);
                    }
                }
            }
            labels.extend(extra);
        }
        if profile == foreplay_player::asset_profile::AssetProfile::Fernbank {
            for label in &mut labels {
                label.field.text =
                    foreplay_player::fernbank_brand::sanitize_fernbank_label(&label.field.text);
            }
        }
        let atlas = build(&labels)?;
        println!(
            "Mounted signs: {} texts, {} triangles",
            count,
            atlas.vertices.len() / 3
        );
        let mut result = Self::from_atlas(device, queue, format, samples, atlas)?;
        result.meters = meters;
        Ok(result)
    }

    fn from_atlas(
        device: &Device,
        queue: &Queue,
        format: TextureFormat,
        samples: u32,
        atlas: Atlas,
    ) -> Result<Self, String> {
        let errors = device.push_error_scope(ErrorFilter::Validation);
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("World signs"),
            source: ShaderSource::Wgsl(
                r#"
struct Frame { clip:mat4x4f, shifts:array<vec4f,2> }
@group(0) @binding(0) var<uniform> frame:Frame;
@group(0) @binding(1) var glyphs:texture_2d<f32>;
@group(0) @binding(2) var linear:sampler;
struct Pixel{@builtin(position) p:vec4f,@location(0) uv:vec2f,@location(1) @interpolate(flat) tint:vec3f}
@vertex fn vs(@location(0) p:vec3f,@location(1) uv:vec2f,@location(2) slot:f32)->Pixel{
    var tint=vec3f(1.,0.97,0.90);
    var offset=vec3f(0.);
    if slot>0. {
        let shift=frame.shifts[u32(slot)-1u];
        offset=shift.xyz;
        // Mirrors the two Select nodes in BP_PlayerProximity_Example.
        if shift.w>0.5 {tint=select(vec3f(0.,1.,0.),vec3f(1.,0.,0.),shift.w>1.5);}
    }
    return Pixel(frame.clip*vec4f(p+offset,1.),uv,tint);
}
@fragment fn fs(v:Pixel)->@location(0) vec4f{
    let inv=1./vec2f(textureDimensions(glyphs));
    let uv=v.uv*inv;
    let fill=textureSample(glyphs,linear,uv).r;
    // A fine dark keyline keeps glyphs legible against pale walls.
    let r=inv*0.95;
    let a=textureSample(glyphs,linear,uv+vec2f(r.x,0.)).r;
    let b=textureSample(glyphs,linear,uv+vec2f(0.,r.y)).r;
    let c=textureSample(glyphs,linear,uv-vec2f(r.x,0.)).r;
    let d=textureSample(glyphs,linear,uv-vec2f(0.,r.y)).r;
    let alpha=max(fill,0.85*max(max(a,b),max(c,d)));
    if alpha<0.01 {discard;}
    return vec4f(mix(vec3f(0.018,0.03,0.044),v.tint,fill),alpha);
}
"#
                .into(),
            ),
        });
        let pass = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("World signs"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[Some(VertexBufferLayout {
                    array_stride: 24,
                    step_mode: VertexStepMode::Vertex,
                    attributes: &vertex_attr_array![0=>Float32x3,1=>Float32x2,2=>Float32],
                })],
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            primitive: PrimitiveState {
                cull_mode: Some(Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: MultisampleState {
                count: samples,
                ..Default::default()
            },
            multiview_mask: None,
            cache: None,
        });
        if let Some(e) = pollster::block_on(errors.pop()) {
            return Err(e.to_string());
        }
        let count = atlas.vertices.len() as u32;
        let vertices = device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("World glyphs"),
            contents: if count == 0 {
                &[0; 24]
            } else {
                bytemuck::cast_slice(&atlas.vertices)
            },
            usage: BufferUsages::VERTEX,
        });
        let clip = device.create_buffer(&BufferDescriptor {
            label: None,
            size: 96,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let [width, height] = atlas.size;
        if width.max(height) > device.limits().max_texture_dimension_2d {
            return Err("sign texture exceeds device limits".into());
        }
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Sign font"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R8Unorm,
            usage: TextureUsages::COPY_DST | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            &atlas.pixels,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width),
                rows_per_image: Some(height),
            },
            texture.size(),
        );
        let view = texture.create_view(&Default::default());
        let filter = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        let frame = device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pass.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: clip.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&filter),
                },
            ],
        });
        Ok(Self {
            pass,
            frame,
            clip,
            vertices,
            meters: Meters::default(),
            spans: atlas.spans,
            visible: Vec::new(),
        })
    }
    pub(crate) fn paint_meters(
        &self,
        game: &Campaign,
        surface: &mut crate::hyper_geometry::HyperGeometry,
    ) -> Result<(), String> {
        self.meters.paint(game, surface)
    }
    pub(crate) fn prepare(
        &mut self,
        q: &Queue,
        clip: Mat4,
        eye: Vec3,
        near: f32,
        game: Option<&Campaign>,
    ) {
        let displays = game.and_then(Campaign::proximity_displays);
        let mut frame = [0f32; 24];
        frame[..16].copy_from_slice(&clip.to_cols_array());
        let mut shifts = [(Vec3::ZERO, 0u8); 2];
        if let Some(displays) = displays {
            for (j, d) in displays.iter().enumerate() {
                let mode = d.state.map_or(0, |inside| if inside { 2 } else { 1 });
                shifts[j] = (d.offset, mode);
                frame[16 + 4 * j..20 + 4 * j]
                    .copy_from_slice(&d.offset.extend(mode as f32).to_array());
            }
        }
        // Skip off-screen labels and respect per-component UE draw distance.
        // Merge adjacent survivors without uploading the static glyphs again.
        let frustum = Frustum::new(clip);
        self.visible.clear();
        for span in &self.spans {
            let delta = if let Some(selector) = span.variant {
                let Some(shift) = selector.shift(game, &shifts) else {
                    continue;
                };
                shift
            } else {
                Vec3::ZERO
            };
            let range = eye.distance_squared(span.location + delta);
            if range < near * near
                || (span.reach > 0. && range > span.reach * span.reach)
                || !frustum.contains(span.bounds.translated(delta))
            {
                continue;
            }
            if let Some(last) = self.visible.last_mut()
                && last.end == span.vertices.start
            {
                last.end = span.vertices.end;
            } else {
                self.visible.push(span.vertices.clone());
            }
        }
        q.write_buffer(&self.clip, 0, bytemuck::cast_slice(&frame));
    }
    pub(crate) fn draw(&self, pass: &mut RenderPass<'_>) {
        if self.visible.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pass);
        pass.set_bind_group(0, &self.frame, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        for vertices in &self.visible {
            pass.draw(vertices.clone(), 0..1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Atlas {
        build(&[Label {
            node: None,
            variant: None,
            model: Mat4::from_cols(
                Vec3::Z.extend(0.),
                (-Vec3::X).extend(0.),
                Vec3::Y.extend(0.),
                Vec3::ZERO.extend(1.),
            ),
            field: Field {
                text: "Hello<br>Port".into(),
                reach: 2.5,
                size: 0.6,
                alignment: "EHTA_Center".into(),
                vertical: "EVRTA_TextCenter".into(),
                chain: serde_json::Value::Null,
            },
        }])
        .unwrap()
    }

    #[test]
    fn glyphs_face_outward_and_align_about_center() {
        let atlas = sample();
        assert_eq!(atlas.vertices.len(), 9 * 6);
        for tri in atlas.vertices.chunks_exact(3) {
            let p = |v: [f32; 6]| Vec3::new(v[0], v[1], v[2]);
            let a = p(tri[0]);
            assert!((p(tri[1]) - a).cross(p(tri[2]) - a).z > 0.);
        }
        for axis in [0, 1] {
            let min = atlas
                .vertices
                .iter()
                .map(|p| p[axis])
                .fold(f32::INFINITY, f32::min);
            let max = atlas
                .vertices
                .iter()
                .map(|p| p[axis])
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(min < 0. && max > 0. && (min + max).abs() < 0.17);
        }
    }

    #[test]
    #[ignore = "requires local Hyper mounted project"]
    fn mounted_scene_texts() {
        let project = foreplay_player::hyper::Project::mount(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../port_mounts/port-archives/hyper-gamedev-suite"),
        )
        .unwrap();
        let game = project.instantiate(project.showcase).unwrap();
        let signs = labels(&game.scene).unwrap();
        let atlas = build(&signs).unwrap();
        println!(
            "{} mounted signs, {} glyphs",
            signs.len(),
            atlas.vertices.len() / 6
        );
        let expected = game
            .scene
            .nodes
            .values()
            .filter_map(|n| {
                if matches!(n.properties.get("hidden"), Some(IrValue::Bool(true))) {
                    return None;
                }
                let IrValue::String(raw) = n.properties.get("fields")? else {
                    return None;
                };
                let obj: serde_json::Value = serde_json::from_str(raw).ok()?;
                Some(obj.get("RenderedSigns")?.as_array()?.len())
            })
            .sum::<usize>();
        assert_eq!(signs.len(), expected);
        assert!(expected > 100 && atlas.vertices.len() > 600);
    }

    #[test]
    #[ignore = "native GPU depth readback"]
    fn occluded_glyphs_leave_no_color() {
        let adapter =
            pollster::block_on(Instance::default().request_adapter(&Default::default())).unwrap();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&Default::default())).unwrap();
        let format = TextureFormat::Rgba8Unorm;
        let mut signs = Signs::from_atlas(&device, &queue, format, 1, sample()).unwrap();
        let size = Extent3d {
            width: 256,
            height: 256,
            depth_or_array_layers: 1,
        };
        let target = |format| {
            device.create_texture(&TextureDescriptor {
                label: None,
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let color = target(format);
        let view = color.create_view(&Default::default());
        let depth = target(TextureFormat::Depth32Float).create_view(&Default::default());
        let mut draw = |z| {
            let clip = bevy_math::proj::orthographic(-1., 1., -1., 1., 0.1, 5.)
                * Mat4::from_translation(Vec3::NEG_Z * 2.);
            signs.prepare(&queue, clip, Vec3::Z * 3., 0., None);
            assert!(signs.visible.is_empty());
            signs.prepare(&queue, clip, Vec3::Z * 2., 0., None);
            assert!(!signs.visible.is_empty());
            let read = device.create_buffer(&BufferDescriptor {
                label: None,
                size: 256 * 256 * 4,
                usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut enc = device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                    label: None,
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &view,
                        resolve_target: None,
                        depth_slice: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color::TRANSPARENT),
                            store: StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                        view: &depth,
                        depth_ops: Some(Operations {
                            load: LoadOp::Clear(z),
                            store: StoreOp::Discard,
                        }),
                        stencil_ops: None,
                    }),
                    ..Default::default()
                });
                signs.draw(&mut pass);
            }
            enc.copy_texture_to_buffer(
                color.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &read,
                    layout: TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(1024),
                        rows_per_image: Some(256),
                    },
                },
                size,
            );
            queue.submit(Some(enc.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            read.slice(..)
                .map_async(MapMode::Read, move |r| tx.send(r).unwrap());
            device
                .poll(PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(15)),
                })
                .unwrap();
            rx.recv().unwrap().unwrap();
            let pixels = read.slice(..).get_mapped_range().unwrap();
            pixels.chunks_exact(4).filter(|p| p[3] > 0).count()
        };
        let visible = draw(1.);
        let blocked = draw(0.);
        println!(
            "{:?} visible {visible} occluded {blocked}",
            adapter.get_info().backend
        );
        assert!(visible > 500);
        assert_eq!(blocked, 0);
    }
}
