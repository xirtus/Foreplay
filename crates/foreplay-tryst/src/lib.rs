// SPDX-License-Identifier: MPL-2.0
//! Tryst: the one frame every Foreplay graphics system meets in.
//!
//! Before Tryst, each system drew its own small world: Fernbank, Tessera and Iguazu each built
//! their own look-at camera, their own sun and sky numbers and their own depth convention, so they
//! could not be drawn into one picture without glue, and each paid again for what another had
//! already done. A [`Frame`] holds what is shared by everything drawn in one frame:
//!
//! - one camera ([`View`]): view, projection, reversed depth, the previous frame's matrix;
//! - one sun and sky ([`Sun`], [`Sky`]);
//! - one wind (the gust field of `foreplay-ground`, which Tessera and Flora already read);
//! - one weather ([`Weather`]: rain, wetness, snow cover).
//!
//! The adapters ([`Frame::scatter_camera`], [`Frame::iguazu_camera`] and friends) hand each
//! system its own types, filled from the same numbers, so a renderer that owns the frame (the
//! first is Fernbank) can draw Tessera's instances and Iguazu's particles in its own passes and
//! light them as it lights everything else. [`FrameUniform`] and [`FRAME_WGSL`] are the same
//! block for shaders.
//!
//! The design and the steps that follow are in the Tryst design doc (shared frame, one light
//! ladder, one geometry path, one particle path, one surface program, one finish).

#![forbid(unsafe_code)]

pub mod skyline;
pub mod falls;
pub mod film;

use bevy_math::{Mat4, Vec3, Vec4};

pub use foreplay_ground::Wind;

/// The one camera of a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub view: Mat4,
    pub proj: Mat4,
    /// `proj * view`.
    pub view_proj: Mat4,
    /// Last frame's `view_proj` (equal to `view_proj` on the first frame or after a cut), for
    /// motion vectors and temporal history.
    pub prev_view_proj: Mat4,
    pub eye: Vec3,
    /// Vertical field of view in radians.
    pub fovy: f32,
    /// Size of the colour target in pixels.
    pub width: u32,
    pub height: u32,
    /// Distance of the near plane in metres.
    pub near: f32,
    /// `None` for an infinite projection.
    pub far: Option<f32>,
    /// The nearest depth is 1 and the farthest 0.
    pub reversed_depth: bool,
}

impl View {
    /// Camera at `eye` looking at `target` (y up), reversed depth with an infinite far plane: the
    /// projection Fernbank and Flora use, and the one every new frame should use (best depth
    /// precision far away, no far plane to clip mountains).
    #[must_use]
    #[allow(deprecated)] // same glam calls as Fernbank's renderer
    pub fn look_at(eye: Vec3, target: Vec3, fovy: f32, width: u32, height: u32, near: f32) -> Self {
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_infinite_reverse_rh(fovy, aspect(width, height), near);
        Self::from_matrices(view, proj, eye, fovy, width, height, near, None, true)
    }

    /// As [`View::look_at`] with normal depth and a far plane: what Tessera's and Iguazu's own
    /// demos use.
    #[must_use]
    #[allow(deprecated)]
    pub fn look_at_normal(eye: Vec3, target: Vec3, fovy: f32, width: u32, height: u32, near: f32, far: f32) -> Self {
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_rh(fovy, aspect(width, height), near, far);
        Self::from_matrices(view, proj, eye, fovy, width, height, near, Some(far), false)
    }

    /// A view from matrices a renderer already has (`reversed_depth` must match `proj`).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn from_matrices(view: Mat4, proj: Mat4, eye: Vec3, fovy: f32, width: u32, height: u32, near: f32, far: Option<f32>, reversed_depth: bool) -> Self {
        let view_proj = proj * view;
        Self { view, proj, view_proj, prev_view_proj: view_proj, eye, fovy, width, height, near, far, reversed_depth }
    }

    /// This frame's view after `previous`: keeps its matrix for motion vectors.
    #[must_use]
    pub fn after(mut self, previous: &View) -> Self {
        self.prev_view_proj = previous.view_proj;
        self
    }

    /// World direction the camera looks along.
    #[must_use]
    pub fn forward(&self) -> Vec3 {
        -self.view.inverse().z_axis.truncate().normalize()
    }

    /// World direction of the screen's right edge.
    #[must_use]
    pub fn right(&self) -> Vec3 {
        self.view.inverse().x_axis.truncate().normalize()
    }

    /// World direction of the screen's top edge.
    #[must_use]
    pub fn up(&self) -> Vec3 {
        self.view.inverse().y_axis.truncate().normalize()
    }

    /// Pixels per metre at 1 m distance (Tessera's LOD and culling scale).
    #[must_use]
    pub fn proj_scale(&self) -> f32 {
        self.height as f32 * 0.5 / (self.fovy * 0.5).tan()
    }

    /// The depth test that keeps what is nearer.
    #[must_use]
    pub fn nearer(&self) -> Nearer {
        if self.reversed_depth { Nearer::Greater } else { Nearer::Less }
    }

    /// Distance along the view axis of a depth-buffer value `d`.
    #[must_use]
    pub fn linear_depth(&self, d: f32) -> f32 {
        let [a, b] = self.depth_linear();
        let denom = d + a;
        let safe = if b >= 0.0 { denom.max(1e-6) } else { denom.min(-1e-6) };
        b / safe
    }

    /// `[a, b]` with distance = `b / (d + a)` for a depth value `d` (normal or reversed, finite
    /// or infinite): the projection's z column and w column, z row. Shaders use it to turn the
    /// depth buffer back into metres (soft particles, fog, depth of field).
    #[must_use]
    pub fn depth_linear(&self) -> [f32; 2] {
        // clip z = a * z_view + b, clip w = -z_view = distance, d = clip z / clip w
        [self.proj.z_axis.z, self.proj.w_axis.z]
    }
}

fn aspect(width: u32, height: u32) -> f32 {
    width.max(1) as f32 / height.max(1) as f32
}

/// Which depth test keeps the nearer surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nearer {
    Less,
    Greater,
}

/// The key light: the sun by day, the moon by night.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sun {
    /// Unit direction towards the light.
    pub dir: Vec3,
    /// Linear radiance the renderer multiplies by its exposure.
    pub color: Vec3,
}

/// Fill light from the sky and bounce from the ground, for systems that light things simply
/// (Tessera's built-in light, Iguazu's particles).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sky {
    pub color: Vec3,
    pub ground: Vec3,
}

/// What falls from the sky and what it leaves behind.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Weather {
    /// Rain rate in mm per hour (0 = dry; 2 drizzle; 10 steady; 50 a downpour).
    pub rain_mm_h: f32,
    /// How wet open surfaces are, 0..1 (foreplay-wetness saturation for ground that is not
    /// tracked cell by cell).
    pub wetness: f32,
    /// Fraction of open ground under snow, 0..1.
    pub snow_cover: f32,
}

/// Everything shared by all systems drawn in one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub view: View,
    /// Seconds since the world started.
    pub time: f32,
    /// Seconds since the last frame.
    pub dt: f32,
    pub sun: Sun,
    pub sky: Sky,
    pub wind: Wind,
    pub weather: Weather,
}

impl Frame {
    /// Tessera's camera.
    #[must_use]
    pub fn scatter_camera(&self) -> tessera_scatter::ScatterCamera {
        tessera_scatter::ScatterCamera {
            view_proj: self.view.view_proj.to_cols_array_2d(),
            position: self.view.eye.to_array(),
            proj_scale: self.view.proj_scale(),
        }
    }

    /// Tessera's built-in light; `translucency` is how much sun passes through leaves (0..1).
    #[must_use]
    pub fn scatter_light(&self, translucency: f32) -> tessera_scatter::ScatterLight {
        tessera_scatter::ScatterLight {
            sun_dir: self.sun.dir.to_array(),
            sun_color: self.sun.color.to_array(),
            translucency,
            sky_color: self.sky.color.to_array(),
            ground_color: self.sky.ground.to_array(),
        }
    }

    /// Iguazu's camera.
    #[must_use]
    pub fn iguazu_camera(&self) -> iguazu::Camera {
        iguazu::Camera {
            view_proj: self.view.view_proj.to_cols_array_2d(),
            eye: self.view.eye.to_array(),
            right: self.view.right().to_array(),
            up: self.view.up().to_array(),
        }
    }

    /// Iguazu's light, with `look` supplying the particle sizes, opacity and the like.
    #[must_use]
    pub fn iguazu_draw(&self, look: iguazu::DrawSettings) -> iguazu::DrawSettings {
        iguazu::DrawSettings {
            sun_dir: self.sun.dir.to_array(),
            sun_color: self.sun.color.to_array(),
            sky_color: self.sky.color.to_array(),
            ground_color: self.sky.ground.to_array(),
            ..look
        }
    }

    /// How Iguazu must test depth to draw into this frame's depth buffer.
    #[must_use]
    pub fn iguazu_depth(&self) -> iguazu::DepthOrder {
        if self.view.reversed_depth { iguazu::DepthOrder::Reversed } else { iguazu::DepthOrder::Normal }
    }

    /// Iguazu's soft-particle input for this frame's depth buffer `depth`.
    #[must_use]
    pub fn iguazu_scene_depth<'a>(&self, depth: &'a wgpu::TextureView, soften: f32) -> iguazu::SceneDepth<'a> {
        iguazu::SceneDepth { depth, linear: self.view.depth_linear(), soften }
    }

    /// The frame as the shader block [`FRAME_WGSL`] declares.
    #[must_use]
    pub fn uniform(&self) -> FrameUniform {
        let v = &self.view;
        FrameUniform {
            view_proj: v.view_proj.to_cols_array_2d(),
            inv_view_proj: v.view_proj.inverse().to_cols_array_2d(),
            prev_view_proj: v.prev_view_proj.to_cols_array_2d(),
            eye: v.eye.extend(v.near).to_array(),
            screen: [v.width as f32, v.height as f32, 1.0 / v.width.max(1) as f32, 1.0 / v.height.max(1) as f32],
            sun_dir: self.sun.dir.extend(0.0).to_array(),
            sun_color: self.sun.color.extend(0.0).to_array(),
            sky_color: self.sky.color.extend(0.0).to_array(),
            ground_color: self.sky.ground.extend(0.0).to_array(),
            wind: [self.wind.velocity[0], self.wind.velocity[1], self.wind.gusts, self.wind.time],
            wind_drift: [self.wind.drift[0], self.wind.drift[1], 0.0, 0.0],
            weather: [self.weather.rain_mm_h, self.weather.wetness, self.weather.snow_cover, 0.0],
            time: [self.time, self.dt, if v.reversed_depth { 1.0 } else { 0.0 }, v.proj_scale()],
        }
    }
}

/// [`Frame`] as a uniform block (std140-safe: only `vec4` and `mat4`). 352 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FrameUniform {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    /// xyz eye, w near plane.
    pub eye: [f32; 4],
    /// width, height, 1/width, 1/height.
    pub screen: [f32; 4],
    pub sun_dir: [f32; 4],
    pub sun_color: [f32; 4],
    pub sky_color: [f32; 4],
    pub ground_color: [f32; 4],
    /// velocity x, velocity z, gusts, time.
    pub wind: [f32; 4],
    /// drift x, drift z.
    pub wind_drift: [f32; 4],
    /// rain mm/h, wetness, snow cover.
    pub weather: [f32; 4],
    /// time, dt, 1 if depth is reversed, pixels per metre at 1 m.
    pub time: [f32; 4],
}

/// WGSL for [`FrameUniform`] and small helpers every system can share. Declare the binding
/// yourself, e.g. `@group(0) @binding(0) var<uniform> tryst: TrystFrame;`.
pub const FRAME_WGSL: &str = include_str!("frame.wgsl");

/// One ambient term from [`Sky`] for a surface facing `normal`: the sky above, the ground below.
#[must_use]
pub fn hemisphere(sky: &Sky, normal: Vec3) -> Vec3 {
    let t = normal.y * 0.5 + 0.5;
    sky.ground.lerp(sky.color, t)
}

/// Clip-space position of `p` (helper for tests and CPU-side culling).
#[must_use]
pub fn clip(view: &View, p: Vec3) -> Vec4 {
    view.view_proj * p.extend(1.0)
}

#[cfg(test)]
mod tests;
