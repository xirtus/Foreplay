//! Port of `src/scene/floaterShadow.js` (`ShadowMaps`): the static sun shadow
//! map (terrain + rocks, re-rendered only when the sun moves) and the dynamic
//! tight-fit ortho floater shadow map (rendered only when floating bodies exist).
//! Both are `Depth32Float`, cleared to 1 (ordinary 0..1 depth, not reversed).

use crate::engine::mat4::{self, Mat4};

/// What `encodeFloaterShadow` reads from a floating body.
#[derive(Clone, Copy, Debug)]
pub struct FloaterBody {
    pub pos: [f32; 3],
    pub radius: f32,
}

pub struct ShadowMaps {
    queue: wgpu::Queue,
    pub sun_size: u32,
    pub float_size: u32,
    pub sun_tex: wgpu::Texture,
    pub float_tex: wgpu::Texture,
    pub sun_depth_view: wgpu::TextureView,
    pub float_depth_view: wgpu::TextureView,
    /// Packed at `WaterShared` floats 112..127.
    pub sun_matrix: Mat4,
    /// Packed at `WaterShared` floats 128..143.
    pub float_matrix: Mat4,
    /// `WaterShared` float 159 (`sunDirBias.w`).
    pub sun_bias: f32,
    /// `WaterShared` float 163 (`sunColorFloatBias.w`); 0 when no floater map this frame.
    pub float_bias: f32,
    /// 64 B: `sun_matrix`; the static shadow draw binds it.
    pub sun_cam_buf: wgpu::Buffer,
    /// 64 B: `float_matrix`.
    pub float_cam_buf: wgpu::Buffer,
    float_cleared: bool,
}

fn depth_pass<'e>(encoder: &'e mut wgpu::CommandEncoder, view: &wgpu::TextureView, label: &str) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view,
            depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

impl ShadowMaps {
    /// `new ShadowMaps(device, sunSize = 4096, floatSize = 1024)` (main.js uses 2048 on mobile).
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, sun_size: u32, float_size: u32) -> Self {
        let max_dim = device.limits().max_texture_dimension_2d;
        let sun_size = sun_size.min(max_dim);
        let float_size = float_size.min(max_dim);
        let mk = |label, size| device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sun_tex = mk("uw-sun-shadow", sun_size);
        let float_tex = mk("uw-float-shadow", float_size);
        let ub = |label| device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: 64, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Self {
            queue: queue.clone(),
            sun_size,
            float_size,
            sun_depth_view: sun_tex.create_view(&Default::default()),
            float_depth_view: float_tex.create_view(&Default::default()),
            sun_tex,
            float_tex,
            sun_matrix: [0.0; 16],
            float_matrix: [0.0; 16],
            sun_bias: (0.05 / (5000.0 - 10.0)) as f32,
            float_bias: 0.0,
            sun_cam_buf: ub("uw-sun-cam"),
            float_cam_buf: ub("uw-float-cam"),
            float_cleared: false,
        }
    }

    /// `sunMatrix` for a sun direction: ortho +-span (220 m inland gorge, else 560 m), 10..5000 m.
    pub fn sun_matrix_for(sun_dir: [f32; 3], inland: bool) -> Mat4 {
        let s = sun_dir.map(f64::from);
        let eye = [s[0] * 2000.0, s[1] * 2000.0, s[2] * 2000.0];
        let up = if s[1].abs() > 0.99 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
        let view = mat4::look_at(eye, [0.0; 3], up);
        // Use the same allocation for both landscapes. The much narrower gorge
        // can resolve the shadow contact of the individual stream rocks.
        let span = if inland { 220.0 } else { 560.0 };
        let proj = mat4::ortho01(-span, span, -span, span, 10.0, 5000.0);
        mat4::multiply(&proj, &view)
    }

    /// `encodeSunShadow`: re-render the static sun shadow map (call when the sun moves).
    pub fn encode_sun_shadow(&mut self, encoder: &mut wgpu::CommandEncoder, sun_dir: [f32; 3], draw_static_shadow: impl FnOnce(&mut wgpu::RenderPass<'_>, &wgpu::Buffer), inland: bool) {
        self.sun_matrix = Self::sun_matrix_for(sun_dir, inland);
        self.queue.write_buffer(&self.sun_cam_buf, 0, bytemuck::cast_slice(&self.sun_matrix));
        let mut pass = depth_pass(encoder, &self.sun_depth_view, "uw-sun-shadow");
        draw_static_shadow(&mut pass, &self.sun_cam_buf);
    }

    /// `encodeFloaterShadow`: tight-fit ortho map around the floating bodies.
    /// Returns true when it drew; clears the map once when there is nothing to draw.
    pub fn encode_floater_shadow(&mut self, encoder: &mut wgpu::CommandEncoder, bodies: &[FloaterBody], sun_dir: [f32; 3], draw_floaters_shadow: impl FnOnce(&mut wgpu::RenderPass<'_>, &wgpu::Buffer)) -> bool {
        let idle = bodies.is_empty() || sun_dir[1] <= 0.01;
        if !self.float_cleared && idle {
            self.float_cleared = true;
            self.float_bias = 0.0;
            let _clear = depth_pass(encoder, &self.float_depth_view, "uw-float-shadow");
            return false;
        }
        if idle {
            self.float_bias = 0.0;
            return false;
        }
        let n = bodies.len() as f64;
        let mut c = [0.0f64; 3];
        for b in bodies {
            for (ci, p) in c.iter_mut().zip(b.pos) {
                *ci += p as f64;
            }
        }
        c = c.map(|v| v / n);
        let mut r = 1.0f64;
        for b in bodies {
            let d = ((b.pos[0] as f64 - c[0]).powi(2) + (b.pos[1] as f64 - c[1]).powi(2) + (b.pos[2] as f64 - c[2]).powi(2)).sqrt() + b.radius as f64;
            if d > r {
                r = d;
            }
        }
        let (near, far) = (1.0, r + 3000.0);
        let eye = [0, 1, 2].map(|i| c[i] + sun_dir[i] as f64 * (r + 20.0));
        let up = if (sun_dir[1] as f64).abs() > 0.99 { [0.0, 0.0, 1.0] } else { [0.0, 1.0, 0.0] };
        let view = mat4::look_at(eye, c, up);
        let proj = mat4::ortho01(-r, r, -r, r, near, far);
        self.float_matrix = mat4::multiply(&proj, &view);
        self.float_bias = (0.03 / (far - near)) as f32;
        self.queue.write_buffer(&self.float_cam_buf, 0, bytemuck::cast_slice(&self.float_matrix));
        self.float_cleared = true;
        let mut pass = depth_pass(encoder, &self.float_depth_view, "uw-float-shadow");
        draw_floaters_shadow(&mut pass, &self.float_cam_buf);
        true
    }
}
