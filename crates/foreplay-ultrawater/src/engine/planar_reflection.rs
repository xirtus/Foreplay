//! Port of `src/engine/PlanarReflection.js`: linear-HDR planar reflection about y = 0.
//! Pass 1: half-res `Rgba16Float` render pass cleared to 0 with a Lengyel
//! Reversed-Z oblique near plane (the caller draws through a closure).
//! Pass 2: compute mip pyramid, encoded in the frame's shared mip compute pass.

#![allow(clippy::neg_cmp_op_on_partial_ord)] // NaN-rejecting comparisons, as upstream

use crate::engine::frustum::extract_frustum_planes_rz;
use crate::engine::mat4::{self, Mat4};
use crate::gpu::mipgen::{MipGenerator, MipPlan};

/// WebGPU Y-down clip [-1,1] -> UV [0,1] (column-major).
pub const CLIP_TO_UV_WEBGPU: Mat4 = [0.5, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0, 1.0];

/// `applyObliqueNearReversedZ`: exact Lengyel (2005) oblique near-plane matrix
/// for Reversed-Z ([1, 0] depth, keeping dot(n, P) + d >= 0).
pub fn apply_oblique_near_reversed_z(proj: &Mat4, view: &Mat4, plane_world: [f64; 4]) -> Mat4 {
    let mut out = *proj;
    let [nx, ny, nz, nd] = plane_world;
    let n_len = (nx * nx + ny * ny + nz * nz).sqrt();
    if !(n_len > 1e-6) {
        return out;
    }
    let (ux, uy, uz, d) = (nx / n_len, ny / n_len, nz / n_len, nd / n_len);
    let v = view.map(f64::from);
    let cx = v[0] * ux + v[4] * uy + v[8] * uz;
    let cy = v[1] * ux + v[5] * uy + v[9] * uz;
    let cz = v[2] * ux + v[6] * uy + v[10] * uz;
    let cw = d - (cx * v[12] + cy * v[13] + cz * v[14]);

    let inv_p = mat4::invert(&out).map(f64::from);
    let o = out.map(f64::from);
    let as_near = cw <= 0.0;
    let qx = if cx < 0.0 { -1.0 } else { 1.0 };
    let qy = if cy < 0.0 { -1.0 } else { 1.0 };
    let qz = if as_near { if o[10] > 1e-9 { 0.0 } else { 1e-4 } } else { 1.0 };
    let vx = inv_p[0] * qx + inv_p[4] * qy + inv_p[8] * qz + inv_p[12];
    let vy = inv_p[1] * qx + inv_p[5] * qy + inv_p[9] * qz + inv_p[13];
    let vz = inv_p[2] * qx + inv_p[6] * qy + inv_p[10] * qz + inv_p[14];
    let vw = inv_p[3] * qx + inv_p[7] * qy + inv_p[11] * qz + inv_p[15];
    if vw.abs() < 1e-9 {
        return out;
    }
    let (qvx, qvy, qvz) = (vx / vw, vy / vw, vz / vw);
    let denom = cx * qvx + cy * qvy + cz * qvz + cw;
    if !(denom > 1e-6) {
        return out;
    }
    let p3q = o[3] * qvx + o[7] * qvy + o[11] * qvz + o[15];
    let s = p3q / denom;
    if as_near {
        out[2] = (o[3] - s * cx) as f32;
        out[6] = (o[7] - s * cy) as f32;
        out[10] = (o[11] - s * cz) as f32;
        out[14] = (o[15] - s * cw) as f32;
    } else {
        out[2] = (s * cx) as f32;
        out[6] = (s * cy) as f32;
        out[10] = (s * cz) as f32;
        out[14] = (s * cw) as f32;
    }
    out
}

/// `visible(frustumPlanes)`: false when the reflected frustum holds only sky.
pub type VisibleFn<'a> = &'a dyn Fn(&[f32; 24]) -> bool;

/// The camera fields `encodeRender` reads from Gelatin's `camState`.
#[derive(Clone, Copy, Debug)]
pub struct ReflectionCamera {
    pub eye: [f32; 3],
    pub target: [f32; 3],
    /// `None` = (0, 1, 0).
    pub up: Option<[f32; 3]>,
    /// `None` = width / height of the reflection target.
    pub aspect: Option<f32>,
    /// Defaults: 50 degrees, 0.5, 80000.
    pub fov_y: Option<f32>,
    pub near: Option<f32>,
    pub far: Option<f32>,
}

pub struct PlanarReflection {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pub scale: f32,
    pub width: u32,
    pub height: u32,
    pub mip_count: u32,
    pub color_tex: Option<wgpu::Texture>,
    pub depth_tex: Option<wgpu::Texture>,
    /// All mips; what water shaders sample (`reflection.colorView`).
    pub color_view: Option<wgpu::TextureView>,
    pub mip0_view: Option<wgpu::TextureView>,
    pub depth_view: Option<wgpu::TextureView>,
    mip_plan: MipPlan,
    needs_mips: bool,
    pub empty_tex: wgpu::Texture,
    /// 1x1 transparent black, bound when reflections are off or the camera is submerged.
    pub empty_view: wgpu::TextureView,
    /// Un-oblique reflected view-proj mapped to UV; main.js packs it at
    /// `WaterShared` floats 96..111.
    pub texture_matrix: Mat4,
    /// Oblique reflected view-proj (written to `cam_buf`).
    pub refl_view_proj: Mat4,
    pub refl_view: Mat4,
    pub refl_eye: [f32; 3],
    /// 144 B: reflViewProj (64) + reflView (64) + eye.xyz, 1.
    pub cam_buf: wgpu::Buffer,
    pub active: bool,
    /// `color_view` when active this frame, else `empty_view`.
    pub active_view: wgpu::TextureView,
    pub version: u32,
    /// uw4-live: the live build samples the reflected depth (`reflectedDepth`)
    /// and puts the oblique Z row into `textureMatrix`.
    pub live: bool,
}

impl PlanarReflection {
    /// `new PlanarReflection(device, mipgen, scale)`. The mip generator is
    /// passed to [`Self::set_size`].
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scale: f32) -> Self {
        let empty_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uw-planar-refl-empty"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &empty_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let empty_view = empty_tex.create_view(&Default::default());
        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor { label: Some("uw-planar-refl-cam"), size: 144, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            scale,
            width: 0,
            height: 0,
            mip_count: 1,
            color_tex: None,
            depth_tex: None,
            color_view: None,
            mip0_view: None,
            depth_view: None,
            live: crate::build::current().is_live(),
            mip_plan: Vec::new(),
            needs_mips: false,
            empty_tex,
            active_view: empty_view.clone(),
            empty_view,
            texture_matrix: [0.0; 16],
            refl_view_proj: [0.0; 16],
            refl_view: [0.0; 16],
            refl_eye: [0.0; 3],
            cam_buf,
            active: false,
            version: 0,
        }
    }

    /// The view water shaders bind: `color_view`, or `empty_view` before the first `set_size`.
    pub fn color_view(&self) -> &wgpu::TextureView {
        self.color_view.as_ref().unwrap_or(&self.empty_view)
    }

    fn release_targets(&mut self) {
        self.color_tex = None;
        self.depth_tex = None;
        self.color_view = None;
        self.mip0_view = None;
        self.depth_view = None;
        self.active_view = self.empty_view.clone();
        self.mip_plan.clear();
        self.needs_mips = false;
        self.active = false;
    }

    /// `setSize`: `scale`-sized target with up to 7 mips.
    pub fn set_size(&mut self, w: u32, h: u32, mipgen: &mut MipGenerator) {
        let rw = ((w as f64 * self.scale as f64).floor() as u32).max(1);
        let rh = ((h as f64 * self.scale as f64).floor() as u32).max(1);
        if rw == self.width && rh == self.height && self.color_tex.is_some() {
            return;
        }
        self.release_targets();
        self.width = rw;
        self.height = rh;
        self.mip_count = 7.min((rw.max(rh) as f64).log2().floor() as u32 + 1);
        let color = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uw-planar-refl"),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: self.mip_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            // COPY_SRC (not upstream) lets tests and captures read the reflection back.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("uw-planar-refl-depth"),
            size: wgpu::Extent3d { width: rw, height: rh, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: if self.live { wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING } else { wgpu::TextureUsages::RENDER_ATTACHMENT },
            view_formats: &[],
        });
        self.color_view = Some(color.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_mip_level: 0, mip_level_count: Some(self.mip_count), ..Default::default() }));
        self.mip0_view = Some(color.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2), base_mip_level: 0, mip_level_count: Some(1), ..Default::default() }));
        self.depth_view = Some(depth.create_view(&Default::default()));
        self.mip_plan = mipgen.prepare_npot_2d(&color, rw, rh, self.mip_count, wgpu::TextureFormat::Rgba16Float);
        self.color_tex = Some(color);
        self.depth_tex = Some(depth);
        self.version += 1;
    }

    fn skip(&mut self) -> bool {
        self.active = false;
        self.active_view = self.empty_view.clone();
        self.needs_mips = false;
        false
    }

    /// `encodeRender`: skips the reflection (and its mips) when disabled, the
    /// eye is at or below y = 0.02, or `visible(planes)` says the reflected
    /// frustum holds only sky. Otherwise opens the reflection render pass and
    /// calls `draw(pass, cam_buf, unoblique_view_proj, sea_clip, refl_view_proj)`
    /// (`reflViewProj` is the oblique matrix the gulls' mirror draw reads).
    pub fn encode_render(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        cam: &ReflectionCamera,
        enabled: bool,
        draw: impl FnOnce(&mut wgpu::RenderPass<'_>, &wgpu::Buffer, Mat4, bool, &Mat4),
        visible: Option<VisibleFn<'_>>,
    ) -> bool {
        if !enabled || self.color_tex.is_none() || cam.eye[1] <= 0.02 {
            return self.skip();
        }
        let e = cam.eye.map(f64::from);
        let t = cam.target.map(f64::from);
        // Mirror eye, target and camera up about y = 0
        let r_eye = [e[0], -e[1], e[2]];
        let r_target = [t[0], -t[1], t[2]];
        let r_up = match cam.up {
            Some(u) => [u[0] as f64, -(u[1] as f64), u[2] as f64],
            None => [0.0, -1.0, 0.0],
        };
        self.refl_view = mat4::look_at(r_eye, r_target, r_up);
        let aspect = cam.aspect.map(f64::from).unwrap_or(self.width as f64 / self.height.max(1) as f64);
        let fov_y = cam.fov_y.map(f64::from).unwrap_or(50.0 * std::f64::consts::PI / 180.0);
        let near = cam.near.map(f64::from).unwrap_or(0.5);
        let far = cam.far.map(f64::from).unwrap_or(80000.0);
        let proj = mat4::perspective_reversed_z(fov_y, aspect, near, far);

        // Un-oblique UV projection matrix for the OceanSurface lookup
        let vp = mat4::multiply(&proj, &self.refl_view);

        // Cull the whole reflection pass + mip dispatches when nothing above
        // water lies inside the reflected frustum.
        if let Some(visible) = visible
            && !visible(&extract_frustum_planes_rz(&vp))
        {
            return self.skip();
        }
        self.texture_matrix = mat4::multiply(&CLIP_TO_UV_WEBGPU, &vp);

        // Lengyel Reversed-Z oblique near plane at y = 0 (keep y >= 0)
        let ob_proj = apply_oblique_near_reversed_z(&proj, &self.refl_view, [0.0, 1.0, 0.0, 0.0]);
        self.refl_view_proj = mat4::multiply(&ob_proj, &self.refl_view);
        if self.live {
            // uw4-live: ocean uses camera-relative directions through the Z row.
            self.texture_matrix[2] = self.refl_view_proj[2];
            self.texture_matrix[6] = self.refl_view_proj[6];
            self.texture_matrix[10] = self.refl_view_proj[10];
            self.texture_matrix[14] = ob_proj[14];
        }
        self.refl_eye = r_eye.map(|v| v as f32);

        let mut cf = [0.0f32; 36];
        cf[..16].copy_from_slice(&self.refl_view_proj);
        cf[16..32].copy_from_slice(&self.refl_view);
        cf[32..35].copy_from_slice(&self.refl_eye);
        cf[35] = 1.0;
        self.queue.write_buffer(&self.cam_buf, 0, bytemuck::cast_slice(&cf));

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("uw-reflection"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: self.mip0_view.as_ref().unwrap(),
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: self.depth_view.as_ref().unwrap(),
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(0.0), store: if self.live { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard } }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            // A grazing view can leave the ordinary projection in place. Only
            // discard submerged triangles on the CPU when the plane is installed.
            let sea_clip = ob_proj[2] != proj[2] || ob_proj[6] != proj[6] || ob_proj[10] != proj[10] || ob_proj[14] != proj[14];
            draw(&mut pass, &self.cam_buf, vp, sea_clip, &self.refl_view_proj);
        }
        self.active = true;
        self.active_view = self.color_view.clone().unwrap();
        self.needs_mips = true;
        true
    }

    /// True when `encode_render` drew this frame and the mips are still due (`_needsMips`).
    pub fn needs_mips(&self) -> bool {
        self.needs_mips
    }

    /// `encodeMips`: the mip pyramid into the frame's shared compute pass.
    pub fn encode_mips(&mut self, pass: &mut wgpu::ComputePass<'_>) {
        if !self.needs_mips {
            return;
        }
        self.needs_mips = false;
        MipGenerator::encode(pass, &self.mip_plan);
    }
}
