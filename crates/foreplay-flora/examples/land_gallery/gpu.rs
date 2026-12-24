// SPDX-License-Identifier: MPL-2.0
//! Draws a scene once and gives back the picture, with haze, sky and tone.
use crate::{Error, Scene};
use bevy_math::Vec3;
use foreplay_tessera_scatter::{ScatterLight, ScatterRenderer, SunShadow, camera};

/// Degrees from bottom to top.
pub const FOV: f32 = 26.0;
/// Drawn this many times larger, then averaged down.
const FINE: u32 = 2;
const SUN: Vec3 = Vec3::new(-0.62, 0.72, 0.52);

const MATERIAL: &str = r"
fn scatter_material(s: ScatterSurface) -> vec4f {
    if (s.material == 1u) { return vec4f(s.uv, s.aux, 1.0); }
    let pixel = max(length(s.world_pos - EYE) * PIXEL, 1e-5);
    let g = soil_forest_floor(s.world_pos, s.normal, pixel, 0.55);
    scatter_normal = normalize(mix(s.normal, g.normal, 0.8));
    return vec4f(g.albedo, mix(0.45, 1.0, g.cavity));
}";

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Gpu {
    pub fn new() -> Result<Self, Error> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
        let limits = wgpu::Limits {
            max_buffer_size: 1 << 30,
            max_storage_buffer_binding_size: 1 << 30,
            ..Default::default()
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_limits: limits.or_worse_values_from(&adapter.limits()),
                ..Default::default()
            }))?;
        Ok(Self { device, queue })
    }

    pub fn picture(&self, scene: &Scene, size: [u32; 2]) -> Result<image::RgbImage, Error> {
        let (device, queue) = (&self.device, &self.queue);
        let [w, h] = size.map(|n| n * FINE);
        let (cf, df) = (
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureFormat::Depth32Float,
        );
        let away = scene.eye.distance(scene.target);
        let pixel = 2.0 * (FOV.to_radians() * 0.5).tan() / h as f32;
        let e = scene.eye;
        let look = format!(
            "{}\nconst EYE = vec3f({:?}, {:?}, {:?});\nconst PIXEL = f32({pixel:?});\n{MATERIAL}",
            foreplay_soil::SOIL_LOOK_WGSL,
            e.x,
            e.y,
            e.z
        );
        let mut sc = ScatterRenderer::with_sun_shadows(device, &scene.protos, &look, cf, df, 4096)?;
        sc.set_instances(device, &scene.things)?;
        let (near, far) = (away * 0.02, away * 60.0);
        let cam = camera::look_at(
            e.into(),
            scene.target.into(),
            FOV.to_radians(),
            w,
            h,
            near,
            far,
        );
        let light = ScatterLight {
            sun_dir: SUN.to_array(),
            sun_color: [3.3, 2.95, 2.45],
            translucency: 0.4,
            sky_color: [0.62, 0.74, 0.95],
            ground_color: [0.20, 0.19, 0.12],
        };
        let sun = SunShadow {
            center: (scene.target * 0.9).to_array(),
            radius: (scene.reach * 1.25).max(scene.high * 0.8),
            reach: scene.high * 2.0 + scene.reach,
            softness: scene.high * 0.004,
        };
        let target = |format| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: None,
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let (color, depth) = (target(cf), target(df));
        let (cv, dv) = (
            color.create_view(&Default::default()),
            depth.create_view(&Default::default()),
        );
        let mut enc = device.create_command_encoder(&Default::default());
        sc.encode_cull_with_sun(queue, &mut enc, &cam, &light, &sun);
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &cv,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dv,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            sc.draw(&mut pass);
        }
        let mut read = |texture: &wgpu::Texture, bytes: u32| {
            let row = (w * bytes).next_multiple_of(256);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: u64::from(row * h),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let layout = wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            };
            let to = wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout,
            };
            enc.copy_texture_to_buffer(texture.as_image_copy(), to, texture.size());
            (buffer, row as usize)
        };
        let (cb, crow) = read(&color, 8);
        let (db, drow) = read(&depth, 4);
        queue.submit([enc.finish()]);
        for b in [&cb, &db] {
            b.slice(..)
                .map_async(wgpu::MapMode::Read, |r| r.expect("map"));
        }
        device.poll(wgpu::PollType::wait_indefinitely())?;
        let (cb, db) = (
            cb.slice(..).get_mapped_range()?.to_vec(),
            db.slice(..).get_mapped_range()?.to_vec(),
        );
        let forward = (scene.target - scene.eye).normalize();
        let half = (FOV.to_radians() * 0.5).tan();
        Ok(image::RgbImage::from_fn(size[0], size[1], |x, y| {
            let mut sum = Vec3::ZERO;
            for (dx, dy) in (0..FINE * FINE).map(|k| (k % FINE, k / FINE)) {
                let (px, py) = ((x * FINE + dx) as usize, (y * FINE + dy) as usize);
                let at = py * crow + px * 8;
                let half16 = |k: usize| f32_of(u16::from_le_bytes([cb[at + k], cb[at + k + 1]]));
                let mut c = Vec3::new(half16(0), half16(2), half16(4));
                let at = py * drow + px * 4;
                let z = f32::from_le_bytes([db[at], db[at + 1], db[at + 2], db[at + 3]]);
                // up in the picture is up in the sky
                let up = forward.y + (1.0 - 2.0 * py as f32 / h as f32) * half;
                let haze = Vec3::new(0.74, 0.80, 0.82);
                let sky = haze.lerp(
                    Vec3::new(0.22, 0.42, 0.74),
                    (up * 2.4).clamp(0.0, 1.0).sqrt(),
                );
                if z == 1.0 {
                    c = sky;
                } else {
                    let dist = near * far / (far - z * (far - near));
                    let thick = 1.0 - (-((dist / away - 1.1).max(0.0) * 0.12)).exp();
                    c = c.lerp(haze, thick);
                }
                sum += tone(c);
            }
            image::Rgb(
                (sum / (FINE * FINE) as f32 * 255.0 + 0.5)
                    .to_array()
                    .map(|v| v as u8),
            )
        }))
    }
}

fn tone(c: Vec3) -> Vec3 {
    let c = c * 0.74;
    let f = (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14);
    f.clamp(Vec3::ZERO, Vec3::ONE).powf(1.0 / 2.2)
}

fn f32_of(h: u16) -> f32 {
    let (e, m) = (i32::from(h >> 10 & 31), f32::from(h & 1023));
    let v = if e == 0 {
        m * 2f32.powi(-24)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e - 15)
    };
    if h >> 15 == 1 { -v } else { v }
}
