// SPDX-License-Identifier: MPL-2.0
use super::{
    scene::{Scene, View},
    seat::Seat,
};
use bevy_math::{Mat4, Vec3};
use bytemuck::{Pod, Zeroable};
use std::path::Path;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Vertex {
    pub(super) pos: [f32; 3],
    tint: [f32; 3],
    kind: f32,
    normal: [f32; 3],
}
impl Vertex {
    pub fn surface(pos: [f32; 3], tint: [f32; 3], normal: [f32; 3]) -> Self {
        Self::surface_layer(pos, tint, normal, 1.0)
    }

    pub fn surface_layer(pos: [f32; 3], tint: [f32; 3], normal: [f32; 3], kind: f32) -> Self {
        Self {
            pos,
            tint,
            kind,
            normal,
        }
    }
    pub fn new(pos: [f32; 3], tint: [f32; 3], kind: f32) -> Self {
        Self {
            pos,
            tint,
            kind,
            normal: [0.0; 3],
        }
    }
}

pub struct Mesh {
    pub vertices: Vec<Vertex>,
    pub(super) indices: Vec<u32>,
}
impl Mesh {
    pub fn empty() -> Self {
        Self {
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }
    pub fn new(tris: &[[u32; 3]]) -> Self {
        let mut mesh = Self::empty();
        mesh.indices.extend(tris.iter().flatten().copied());
        mesh
    }
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }
    pub fn min_y(&self) -> f32 {
        self.vertices
            .iter()
            .map(|v| v.pos[1])
            .fold(f32::INFINITY, f32::min)
    }
    pub fn push(&mut self, points: impl IntoIterator<Item = Vertex>, tris: &[[u32; 3]]) {
        self.extend_surface(points, tris.iter().copied());
    }
    pub fn extend_surface(
        &mut self,
        points: impl IntoIterator<Item = Vertex>,
        tris: impl Iterator<Item = [u32; 3]>,
    ) {
        let start = self.vertices.len() as u32;
        self.vertices.extend(points);
        self.indices.extend(tris.flatten().map(|i| start + i));
    }

    pub fn refresh_normals_near(&mut self, height: f32, band: f32) {
        let mut normals = vec![Vec3::ZERO; self.vertices.len()];
        for triangle in self.indices.chunks_exact(3) {
            let ids = [triangle[0], triangle[1], triangle[2]].map(|i| i as usize);
            let [a, b, c] = ids.map(|i| Vec3::from_array(self.vertices[i].pos));
            let normal = (b - a).cross(c - a);
            for i in ids {
                normals[i] += normal;
            }
        }
        for (vertex, n) in self.vertices.iter_mut().zip(normals) {
            let t = (1.0 - (vertex.pos[1] - height).abs() / band).clamp(0.0, 1.0);
            let old = Vec3::from_array(vertex.normal);
            vertex.normal = old
                .lerp(n.normalize_or(old), t)
                .normalize_or(old)
                .to_array();
        }
    }
}

struct Stream {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    count: u32,
}
impl Stream {
    fn new(device: &wgpu::Device) -> Self {
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Genny squat geometry"),
                size: 4,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        Self {
            vertices: buffer(wgpu::BufferUsages::VERTEX),
            indices: buffer(wgpu::BufferUsages::INDEX),
            count: 0,
        }
    }
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mesh: &Mesh) {
        fn write(
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            buffer: &mut wgpu::Buffer,
            bytes: &[u8],
        ) {
            if bytes.is_empty() {
                return;
            }
            if buffer.size() < bytes.len() as u64 {
                *buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Genny squat geometry"),
                    size: (bytes.len() as u64).next_power_of_two(),
                    usage: buffer.usage(),
                    mapped_at_creation: false,
                });
            }
            queue.write_buffer(buffer, 0, bytes);
        }
        write(
            device,
            queue,
            &mut self.vertices,
            bytemuck::cast_slice(&mesh.vertices),
        );
        write(
            device,
            queue,
            &mut self.indices,
            bytemuck::cast_slice(&mesh.indices),
        );
        self.count = mesh.indices.len() as u32;
    }
    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.count == 0 {
            return;
        }
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..self.count, 0, 0..1);
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Camera {
    matrix: [[f32; 4]; 4],
    eye: [f32; 4],
    layer: [f32; 4],
}

pub struct Draw {
    format: wgpu::TextureFormat,
    pipeline: wgpu::RenderPipeline,
    camera: wgpu::Buffer,
    binding: wgpu::BindGroup,
    floor: Stream,
    chair: Option<Stream>,
    skin: Stream,
    inside: Stream,
    bones: Stream,
    depth: Option<(u32, u32, wgpu::TextureView)>,
    pub face_closeup: bool,
}
impl Draw {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        ground: f32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Genny squat scene"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Genny squat depth raster"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<Vertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0=>Float32x3, 1=>Float32x3, 2=>Float32, 3=>Float32x3],
                })],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let camera = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Genny squat camera"),
            contents: bytemuck::bytes_of(&Camera::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let mut floor = Stream::new(device);
        let mut mesh = Mesh::new(&[[0, 1, 2], [0, 2, 3]]);
        mesh.vertices.extend(
            [
                [-3., ground, -3.],
                [-3., ground, 3.],
                [3., ground, 3.],
                [3., ground, -3.],
            ]
            .map(|pos| Vertex::new(pos, [0.035, 0.057, 0.069], 0.0)),
        );
        floor.upload(device, queue, &mesh);
        Self {
            format,
            pipeline,
            camera,
            binding,
            floor,
            chair: None,
            skin: Stream::new(device),
            inside: Stream::new(device),
            bones: Stream::new(device),
            depth: None,
            face_closeup: false,
        }
    }

    pub fn add_chair(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, seat: &Seat) {
        let chair = foreplay_polyamour::reading_room_chair(1.0);
        let mut stream = Stream::new(device);
        let mut mesh = Mesh {
            vertices: Vec::with_capacity(chair.vertices.len()),
            indices: chair.indices,
        };
        mesh.vertices
            .extend(chair.vertices.into_iter().map(|vertex| {
                let [x, y, z] = vertex.pos;
                let [nx, ny, nz] = vertex.normal;
                Vertex::surface_layer(
                    (seat.origin + Vec3::new(z, y, -x)).to_array(),
                    [0.28, 0.17, 0.078],
                    [nz, ny, -nx],
                    3.0,
                )
            }));
        stream.upload(device, queue, &mesh);
        self.chair = Some(stream);
    }

    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        view: View,
    ) {
        self.skin.upload(device, queue, &scene.skin);
        if view != View::Skin {
            self.inside.upload(device, queue, &scene.inside);
            self.bones.upload(device, queue, &scene.bones);
        }
    }

    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::Texture,
        scene: &Scene,
        view: View,
        yaw: f32,
        query: Option<(&wgpu::QuerySet, u32, u32)>,
    ) {
        let size = target.size();
        if self
            .depth
            .as_ref()
            .is_none_or(|(w, h, _)| (*w, *h) != (size.width, size.height))
        {
            let z = device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some("Genny squat depth"),
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Depth32Float,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&Default::default());
            self.depth = Some((size.width, size.height, z));
        }
        let relative_y = if self.face_closeup { 0.922 } else { 0.46 };
        let (yaw, elevation, roll) = scene.facewarp.as_ref().map_or(
            (yaw, if self.face_closeup { 0.0 } else { 1.30 }, 0.0),
            |warp| {
                let [yaw, pitch, roll] = warp.camera(scene.face_frame);
                (yaw, pitch.tan() * 4.8, roll)
            },
        );
        let aim = Vec3::new(0.0, scene.ground + relative_y * scene.height, 0.05);
        let eye = aim + Vec3::new(yaw.sin() * 4.8, elevation, yaw.cos() * 4.8);
        let up = bevy_math::Quat::from_axis_angle((eye - aim).normalize(), roll) * Vec3::Y;
        let aspect = size.width as f32 / size.height as f32;
        let half = if self.face_closeup {
            0.085 * scene.height
        } else {
            1.17 * scene.height / 2.0
        };
        let clip = Mat4::orthographic_rh(-half * aspect, half * aspect, -half, half, 0.1, 18.0);
        queue.write_buffer(
            &self.camera,
            0,
            bytemuck::bytes_of(&Camera {
                matrix: (clip * Mat4::look_at_rh(eye, aim, up)).to_cols_array_2d(),
                eye: eye.extend(1.0).to_array(),
                layer: [
                    if view == View::Cutaway { 1.0 } else { 0.0 },
                    yaw.sin().signum(),
                    0.,
                    0.,
                ],
            }),
        );
        let color = target.create_view(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Genny squat scene"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.012,
                        g: 0.019,
                        b: 0.026,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth.as_ref().expect("depth target").2,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: query.map(|(set, start, end)| wgpu::RenderPassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: Some(start),
                end_of_pass_write_index: Some(end),
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.binding, &[]);
        self.floor.draw(&mut pass);
        if let Some(chair) = &self.chair {
            chair.draw(&mut pass);
        }
        if view != View::Bones {
            self.skin.draw(&mut pass);
        }
        if view != View::Skin {
            self.bones.draw(&mut pass);
            if view == View::Cutaway {
                self.inside.draw(&mut pass);
            }
        }
    }

    pub fn capture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &Scene,
        view: View,
        yaw: f32,
        output: &Path,
    ) -> Result<(), String> {
        let size = wgpu::Extent3d {
            width: 1152,
            height: 768,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Genny squat capture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let read = staging(device, u64::from(size.width * size.height * 4));
        let mut enc = device.create_command_encoder(&Default::default());
        self.encode(device, queue, &mut enc, &texture, scene, view, yaw, None);
        enc.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &read,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(size.width * 4),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        queue.submit([enc.finish()]);
        let mut pixels = mapped(device, &read)?;
        if matches!(
            self.format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        ) {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        if !pixels.chunks_exact(4).any(|p| p != &pixels[..4]) {
            return Err("capture was blank".into());
        }
        image::save_buffer(
            output,
            &pixels,
            size.width,
            size.height,
            image::ColorType::Rgba8,
        )
        .map_err(|e| e.to_string())
    }
}

pub fn staging(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Genny squat capture readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
pub fn mapped(device: &wgpu::Device, read: &wgpu::Buffer) -> Result<Vec<u8>, String> {
    let (tx, rx) = std::sync::mpsc::channel();
    read.slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| e.to_string())?;
    rx.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let data = read
        .slice(..)
        .get_mapped_range()
        .map_err(|e| e.to_string())?
        .to_vec();
    read.unmap();
    Ok(data)
}
