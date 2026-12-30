// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A macro lens for a level: shallow focus from the finished picture and its depth.

pub const LENS_WGSL: &str = include_str!("../shaders/lens.wgsl");

/// What the lens is set to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensSettings {
    /// Distance of the plane of focus (m).
    pub focus_m: f32,
    /// Width of the opening (m): 0.025 is a 100 mm macro lens at f/4.
    pub aperture_m: f32,
}

/// The camera the picture was taken with.
#[derive(Clone, Copy, Debug)]
pub struct LensCamera {
    pub inv_view_proj: [[f32; 4]; 4],
    pub eye: [f32; 3],
    /// Unit vector the camera looks along.
    pub forward: [f32; 3],
    /// Vertical field of view (radians) and picture height (px).
    pub fov_y: f32,
    pub height_px: u32,
}

/// Blur radius in pixels of a point at `distance_m`.
#[must_use]
pub fn blur_px(lens: &LensSettings, fov_y: f32, height_px: u32, distance_m: f32) -> f32 {
    scale(lens, fov_y, height_px) * (1.0 / lens.focus_m - 1.0 / distance_m).abs()
}
fn scale(lens: &LensSettings, fov_y: f32, height_px: u32) -> f32 {
    0.5 * lens.aperture_m * 0.5 * height_px as f32 / (0.5 * fov_y).tan()
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LensUniform {
    unproject: [[f32; 4]; 4],
    dial: [f32; 4],
    forward: [f32; 4],
    eye: [f32; 4],
}

struct CachedLensBind {
    picture: wgpu::TextureView,
    depth: wgpu::TextureView,
    group: wgpu::BindGroup,
}

pub struct LensPass {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniform: wgpu::Buffer,
    sampler: wgpu::Sampler,
    bind_cache: std::sync::Mutex<Option<CachedLensBind>>,
    srgb: bool,
}

impl LensPass {
    #[must_use]
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("macro lens"),
            source: wgpu::ShaderSource::Wgsl(LENS_WGSL.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("macro lens"),
            layout: None,
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_full"), compilation_options: Default::default(), buffers: &[] },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_lens"),
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        Self {
            layout: pipeline.get_bind_group_layout(0),
            pipeline,
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("macro lens"),
                size: std::mem::size_of::<LensUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            bind_cache: std::sync::Mutex::new(None),
            srgb: format.is_srgb(),
        }
    }

    /// Fill `pass` with `picture` as the lens sees it.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut wgpu::RenderPass<'_>,
        camera: &LensCamera,
        lens: &LensSettings,
        picture: &wgpu::TextureView,
        depth: &wgpu::TextureView,
    ) {
        let widest = 0.045 * camera.height_px as f32;
        let u = LensUniform {
            unproject: camera.inv_view_proj,
            dial: [
                lens.focus_m,
                scale(lens, camera.fov_y, camera.height_px),
                widest,
                f32::from(u8::from(self.srgb)),
            ],
            forward: [camera.forward[0], camera.forward[1], camera.forward[2], 0.0],
            eye: [camera.eye[0], camera.eye[1], camera.eye[2], 0.0],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let mut cache = self.bind_cache.lock().unwrap_or_else(|e| e.into_inner());
        let hit = cache.as_ref().is_some_and(|c| c.picture == *picture && c.depth == *depth);
        if !hit {
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("macro lens"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(picture) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(depth) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                ],
            });
            *cache = Some(CachedLensBind {
                picture: picture.clone(),
                depth: depth.clone(),
                group,
            });
        }
        let group = &cache.as_ref().expect("lens bind group cached").group;
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_macro_lens_holds_a_few_millimetres() {
        // 100 mm at f/4, 0.35 m away, 20 degrees tall: sharp within a few mm, soft far off.
        let lens = LensSettings { focus_m: 0.35, aperture_m: 0.025 };
        let at = |d| blur_px(&lens, 0.35, 1080, d);
        assert!(at(0.35) < 1e-3);
        assert!(at(0.352) < 1.0, "{}", at(0.352));
        assert!(at(0.40) > 10.0 && at(10.0) > at(0.40));
    }

    #[test]
    fn lens_uniform_layout_matches_shader_112_bytes() {
        assert_eq!(std::mem::size_of::<LensUniform>(), 112);
    }
}
