//! UE 5.9 `FirstPersonSceneExtension` & `FirstPersonWorldSpaceProjection` (`#077`).
//!
//! Clean-room `MPL-2.0` Rust implementation of single-pass dual-FOV first-person viewmodel
//! rendering with anti-wall-clip depth compression:
//! - Decouples world camera FOV (e.g., `75°..120°` ultrawide) from distortion-free weapon/hands
//!   FOV (e.g., `65°`), keeping viewmodel screen-space size invariant across world FOV changes.
//! - Compresses viewmodel camera-space Z depth into `[near, near + fp_depth_range]` inside the
//!   single main scene pass—preventing a `1.2 m` sniper barrel from clipping into a `0.3 m` wall
//!   (`z_ndc_fp < z_ndc_wall`) with zero extra render pass.
//! - Preserves unmodified world-space coordinates and normals for PBR lighting, shadow rays
//!   (`FirstPersonSelfShadow`), and world-space reflection/shadow proxies
//!   (`FirstPersonWorldSpaceRepresentation`).
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use bevy_ecs::prelude::Component;
use bevy_math::{Mat4, Quat, Vec3, Vec4};
use foreplay_ir::FeelSpecKnob;
use serde::{Deserialize, Serialize};

use crate::FpsError;
use crate::finite_math::{
    Fnv1a64, safe_clamp_f32, safe_normalize_vec3, sanitize_f32, sanitize_quat, sanitize_vec3,
};

mod serde_quat {
    use bevy_math::Quat;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(q: &Quat, s: S) -> Result<S::Ok, S::Error> {
        [q.x, q.y, q.z, q.w].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Quat, D::Error> {
        let [x, y, z, w] = <[f32; 4]>::deserialize(d)?;
        Ok(Quat::from_xyzw(x, y, z, w))
    }
}

mod serde_vec4 {
    use bevy_math::Vec4;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &Vec4, s: S) -> Result<S::Ok, S::Error> {
        [v.x, v.y, v.z, v.w].serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec4, D::Error> {
        let [x, y, z, w] = <[f32; 4]>::deserialize(d)?;
        Ok(Vec4::new(x, y, z, w))
    }
}

mod serde_mat4 {
    use bevy_math::Mat4;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(m: &Mat4, s: S) -> Result<S::Ok, S::Error> {
        m.to_cols_array().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Mat4, D::Error> {
        let cols = <[f32; 16]>::deserialize(d)?;
        Ok(Mat4::from_cols_array(&cols))
    }
}

/// First-person rendering classification (`Mirrors FPrimitiveSceneProxy::IsFirstPerson` /
/// `IsFirstPersonWorldSpaceRepresentation`).
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum FirstPersonPrimitiveTag {
    /// Standard world-space geometry unaffected by first-person FOV/depth remapping.
    #[default]
    None,
    /// Viewmodel primitive rendered with dual-FOV & anti-clip depth compression.
    ///
    /// `interpolation_alpha` mirrors `UMaterialExpressionFirstPersonOutput` (`0.0` = world space,
    /// `1.0` = full first-person anti-clip space).
    FirstPersonViewmodel { interpolation_alpha: f32 },
    /// Full-scale world-space twin hidden from primary camera rays so true world shadows and
    /// raytraced reflections remain geometrically accurate.
    FirstPersonWorldSpaceRepresentation,
}

/// Configuration for UE 5.9-style dual-FOV and anti-clip depth compression (`#077`).
#[derive(Component, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FirstPersonRenderConfig {
    /// World camera vertical field of view in degrees (e.g., `75°..120°`).
    pub world_fov_y_deg: f32,
    /// Distortion-free first-person viewmodel vertical FOV in degrees (e.g., `65°`).
    pub first_person_fov_y_deg: f32,
    /// Viewport width / height aspect ratio.
    pub aspect_ratio: f32,
    /// Camera near clip plane distance in meters (`> 0`).
    pub near_plane: f32,
    /// Camera far clip plane distance in meters (`> near_plane`).
    pub far_plane: f32,
    /// Compressed viewmodel camera-space depth band `[near_plane, near_plane + fp_depth_range]` (meters).
    pub fp_depth_range: f32,
    /// Maximum viewmodel extent distance (meters) mapped onto `near_plane + fp_depth_range`.
    pub viewmodel_far: f32,
    /// Linear view-space scale factor (`Mirrors FMinimalViewInfo::FirstPersonScale`) for bounds/matrices.
    pub first_person_scale: f32,
    /// Normal bias (meters) applied to world-space self-shadow ray origins.
    pub shadow_normal_bias: f32,
    /// Enables independent first-person FOV correction (`Mirrors bUseFirstPersonParameters`).
    pub enable_first_person_fov: bool,
    /// Enables `[near, near + fp_depth_range]` anti-wall-clip depth compression.
    pub enable_depth_compression: bool,
}

impl Default for FirstPersonRenderConfig {
    fn default() -> Self {
        Self {
            world_fov_y_deg: 90.0,
            first_person_fov_y_deg: 65.0,
            aspect_ratio: 16.0 / 9.0,
            near_plane: 0.05,
            far_plane: 1000.0,
            fp_depth_range: 0.20,
            viewmodel_far: 10.0,
            first_person_scale: 0.20,
            shadow_normal_bias: 0.005,
            enable_first_person_fov: true,
            enable_depth_compression: true,
        }
    }
}

impl FirstPersonRenderConfig {
    /// Exports live-tunable `FeelSpecKnob` metadata for editor and AI agents.
    #[must_use]
    pub fn feel_specs(&self) -> Vec<FeelSpecKnob> {
        vec![
            FeelSpecKnob {
                key: "fp_scene.world_fov_y_deg".into(),
                intent: "World camera vertical FOV (deg)".into(),
                unit: "deg".into(),
                min: 50.0,
                max: 130.0,
                default_value: f64::from(self.world_fov_y_deg),
            },
            FeelSpecKnob {
                key: "fp_scene.first_person_fov_y_deg".into(),
                intent: "Viewmodel vertical FOV decoupled from world FOV (deg)".into(),
                unit: "deg".into(),
                min: 30.0,
                max: 100.0,
                default_value: f64::from(self.first_person_fov_y_deg),
            },
            FeelSpecKnob {
                key: "fp_scene.fp_depth_range".into(),
                intent: "Compressed anti-wall-clip Z range beyond near plane (m)".into(),
                unit: "m".into(),
                min: 0.05,
                max: 0.50,
                default_value: f64::from(self.fp_depth_range),
            },
            FeelSpecKnob {
                key: "fp_scene.first_person_scale".into(),
                intent: "Linear view-space FirstPersonScale for world-to-FP bounds".into(),
                unit: "ratio".into(),
                min: 0.02,
                max: 1.0,
                default_value: f64::from(self.first_person_scale),
            },
        ]
    }

    /// Applies a single `FeelSpecKnob` update by key.
    pub fn apply_feel_knob(&mut self, key: &str, value: f32) -> Result<(), FpsError> {
        match key {
            "fp_scene.world_fov_y_deg" => {
                self.world_fov_y_deg = safe_clamp_f32(value, 50.0, 130.0, self.world_fov_y_deg);
            }
            "fp_scene.first_person_fov_y_deg" => {
                self.first_person_fov_y_deg =
                    safe_clamp_f32(value, 30.0, 100.0, self.first_person_fov_y_deg);
            }
            "fp_scene.fp_depth_range" => {
                self.fp_depth_range = safe_clamp_f32(value, 0.05, 0.50, self.fp_depth_range);
            }
            "fp_scene.first_person_scale" => {
                self.first_person_scale = safe_clamp_f32(value, 0.02, 1.0, self.first_person_scale);
            }
            _ => return Err(FpsError::UnknownFeelKnob(key.to_string())),
        }
        Ok(())
    }

    /// Canonical 64-bit FNV-1a digest over all render configuration fields.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_f32(self.world_fov_y_deg);
        h.write_f32(self.first_person_fov_y_deg);
        h.write_f32(self.aspect_ratio);
        h.write_f32(self.near_plane);
        h.write_f32(self.far_plane);
        h.write_f32(self.fp_depth_range);
        h.write_f32(self.viewmodel_far);
        h.write_f32(self.first_person_scale);
        h.write_f32(self.shadow_normal_bias);
        h.write_bool(self.enable_first_person_fov);
        h.write_bool(self.enable_depth_compression);
        h.finish()
    }
}

#[inline]
fn look_to_rh(eye: Vec3, dir: Vec3, up: Vec3) -> Mat4 {
    let eye = sanitize_vec3(eye, Vec3::ZERO);
    let f = safe_normalize_vec3(dir, Vec3::NEG_Z);
    let up = safe_normalize_vec3(up, Vec3::Y);
    let s = safe_normalize_vec3(f.cross(up), Vec3::X);
    let u = s.cross(f);
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

#[inline]
fn perspective_rh_zero_to_one(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let g = 1.0 / (0.5 * fov_y_rad).tan();
    let a = far / (far - near);
    let b = -(far * near) / (far - near);
    Mat4::from_cols(
        Vec4::new(g / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, g, 0.0, 0.0),
        Vec4::new(0.0, 0.0, -a, -1.0),
        Vec4::new(0.0, 0.0, b, 0.0),
    )
}

/// Camera pose in right-handed world space (`-Z` local forward, `+Y` local up, `+X` local right).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CameraFramePose {
    #[serde(with = "crate::serde_vec3")]
    pub position: Vec3,
    #[serde(with = "serde_quat")]
    pub rotation: Quat,
}

impl CameraFramePose {
    /// Creates a camera pose from position and orientation quaternion.
    #[must_use]
    pub fn new(position: Vec3, rotation: Quat) -> Self {
        Self {
            position: sanitize_vec3(position, Vec3::ZERO),
            rotation: sanitize_quat(rotation),
        }
    }

    /// Builds a right-handed camera pose looking from `position` along `forward` with `up`.
    #[must_use]
    pub fn from_forward_up(position: Vec3, forward: Vec3, up: Vec3) -> Self {
        let pos = sanitize_vec3(position, Vec3::ZERO);
        let view = look_to_rh(
            pos,
            safe_normalize_vec3(forward, Vec3::NEG_Z),
            safe_normalize_vec3(up, Vec3::Y),
        );
        let (_, rot, _) = view.inverse().to_scale_rotation_translation();
        Self {
            position: pos,
            rotation: sanitize_quat(rot),
        }
    }

    /// Computes the right-handed `world_to_view` matrix.
    #[must_use]
    pub fn view_matrix(&self) -> Mat4 {
        let pos = sanitize_vec3(self.position, Vec3::ZERO);
        let rot = sanitize_quat(self.rotation);
        let forward = safe_normalize_vec3(rot * Vec3::NEG_Z, Vec3::NEG_Z);
        let up = safe_normalize_vec3(rot * Vec3::Y, Vec3::Y);
        look_to_rh(pos, forward, up)
    }
}

/// Evaluated world & first-person view/projection matrices (`Mirrors FViewMatrices` FP state).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FirstPersonViewMatrices {
    #[serde(with = "serde_mat4")]
    pub world_to_view: Mat4,
    #[serde(with = "serde_mat4")]
    pub view_to_world: Mat4,
    #[serde(with = "serde_mat4")]
    pub world_projection: Mat4,
    #[serde(with = "serde_mat4")]
    pub world_view_projection: Mat4,
    #[serde(with = "serde_mat4")]
    pub first_person_projection: Mat4,
    #[serde(with = "serde_mat4")]
    pub first_person_view_projection: Mat4,
    #[serde(with = "serde_mat4")]
    pub world_to_first_person: Mat4,
    #[serde(with = "serde_mat4")]
    pub first_person_to_world: Mat4,
    pub fov_correction_factor: f32,
    pub first_person_scale: f32,
    pub max_fp_ndc_z: f32,
    pub near_plane: f32,
    pub far_plane: f32,
    pub fp_depth_range: f32,
    pub viewmodel_far: f32,
    pub shadow_normal_bias: f32,
    pub enable_depth_compression: bool,
}

impl FirstPersonViewMatrices {
    /// Projects a standard world-space point into `[x_ndc, y_ndc, z_ndc]` (`z_ndc in [0, 1]`).
    #[must_use]
    pub fn project_world_point_ndc(&self, world_pos: Vec3) -> Vec3 {
        let world_pos = sanitize_vec3(world_pos, Vec3::ZERO);
        let clip = self.world_view_projection * world_pos.extend(1.0);
        if clip.is_finite() && clip.w.abs() > 1e-6 {
            sanitize_vec3(clip.truncate() / clip.w, Vec3::ZERO)
        } else {
            Vec3::ZERO
        }
    }

    /// Projects a world-space viewmodel point into `[x_ndc, y_ndc, z_ndc]` via `first_person_view_projection`.
    #[must_use]
    pub fn project_first_person_point_ndc(&self, world_pos: Vec3) -> Vec3 {
        let world_pos = sanitize_vec3(world_pos, Vec3::ZERO);
        let clip = self.first_person_view_projection * world_pos.extend(1.0);
        if clip.is_finite() && clip.w.abs() > 1e-6 {
            sanitize_vec3(clip.truncate() / clip.w, Vec3::ZERO)
        } else {
            Vec3::ZERO
        }
    }

    /// Verifies all stored matrices are finite and non-singular (`det != 0`).
    #[must_use]
    pub fn is_finite_and_invertible(&self) -> bool {
        let mats = [
            self.world_to_view,
            self.view_to_world,
            self.world_projection,
            self.world_view_projection,
            self.first_person_projection,
            self.first_person_view_projection,
            self.world_to_first_person,
            self.first_person_to_world,
        ];
        mats.iter().all(|m| {
            m.to_cols_array().iter().all(|x| x.is_finite()) && m.determinant().abs() > 1e-12
        })
    }
}

/// Output of [`transform_viewmodel_vertex_anti_clip`] preserving lighting world space alongside
/// anti-clipped screen/depth coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FirstPersonVertexOutput {
    /// Homogeneous clip coordinates fed to the single-pass rasterizer (`[0, 1]` depth).
    #[serde(with = "serde_vec4")]
    pub clip_position: Vec4,
    /// Post-perspective-divide NDC (`z in [0, 1]`, closer objects have smaller `z`).
    #[serde(with = "crate::serde_vec3")]
    pub ndc_position: Vec3,
    /// Camera-space coordinate after FOV correction and depth compression (`-z in [near, near + fp_depth_range]`).
    #[serde(with = "crate::serde_vec3")]
    pub anti_clip_view_position: Vec3,
    /// World-space equivalent of `anti_clip_view_position` for unified world-pass pipelines.
    #[serde(with = "crate::serde_vec3")]
    pub anti_clip_world_position: Vec3,
    /// Unmodified original world-space position preserved for PBR lighting and reflections.
    #[serde(with = "crate::serde_vec3")]
    pub lighting_world_position: Vec3,
    /// Unmodified normalized world-space surface normal preserved for lighting.
    #[serde(with = "crate::serde_vec3")]
    pub lighting_world_normal: Vec3,
    /// World-space self-shadow ray origin biased along `lighting_world_normal` (`FirstPersonSelfShadow.usf`).
    #[serde(with = "crate::serde_vec3")]
    pub shadow_ray_origin: Vec3,
    /// Effective camera forward depth (`-anti_clip_view_position.z`) in meters.
    pub effective_camera_depth: f32,
}

/// Evaluates world and anti-clip first-person projection/view matrices (`Mirrors FViewMatrices::Init`).
#[must_use]
pub fn evaluate_first_person_view_projection(
    config: &FirstPersonRenderConfig,
    camera: &CameraFramePose,
) -> FirstPersonViewMatrices {
    let near = safe_clamp_f32(config.near_plane, 1e-4, 1.0e3, 0.05);
    let far = safe_clamp_f32(
        config.far_plane,
        near + 1.0,
        1.0e6,
        (near + 1000.0).min(1.0e6),
    );
    let aspect = safe_clamp_f32(config.aspect_ratio, 1e-3, 100.0, 16.0 / 9.0);
    let fp_depth_range = safe_clamp_f32(config.fp_depth_range, 1e-3, (far - near).max(1e-3), 0.20);
    let vm_min = near + fp_depth_range + 1e-2;
    let viewmodel_far = safe_clamp_f32(config.viewmodel_far, vm_min, 1.0e6, vm_min.max(10.0));
    let fp_scale = safe_clamp_f32(config.first_person_scale, 1e-4, 1.0, 0.20);

    let world_fov_deg = safe_clamp_f32(config.world_fov_y_deg, 5.0, 170.0, 90.0);
    let world_fov_rad = world_fov_deg.to_radians();
    let fp_fov_deg = if config.enable_first_person_fov {
        safe_clamp_f32(config.first_person_fov_y_deg, 5.0, 170.0, 65.0)
    } else {
        world_fov_deg
    };
    let fp_fov_rad = fp_fov_deg.to_radians();

    let tan_half_world = (world_fov_rad * 0.5).tan();
    let tan_half_fp = (fp_fov_rad * 0.5).tan();
    let fov_correction_factor = tan_half_world / tan_half_fp;

    let world_to_view = camera.view_matrix();
    let view_to_world = world_to_view.inverse();

    let world_projection = perspective_rh_zero_to_one(world_fov_rad, aspect, near, far);
    let world_view_projection = world_projection * world_to_view;

    let (first_person_projection, max_fp_ndc_z) = if config.enable_depth_compression {
        let d_cap = near + fp_depth_range;
        let cap_clip = world_projection * Vec4::new(0.0, 0.0, -d_cap, 1.0);
        let z_cap = if cap_clip.is_finite() && cap_clip.w.abs() > 1e-6 {
            safe_clamp_f32(cap_clip.z / cap_clip.w, 1e-4, 0.999_9, 0.5)
        } else {
            0.5
        };
        let a_fp = z_cap * viewmodel_far / (viewmodel_far - near);
        let b_fp = -a_fp * near;
        let x_scale = 1.0 / (aspect * tan_half_fp);
        let y_scale = 1.0 / tan_half_fp;
        let proj = Mat4::from_cols(
            Vec4::new(x_scale, 0.0, 0.0, 0.0),
            Vec4::new(0.0, y_scale, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -a_fp, -1.0),
            Vec4::new(0.0, 0.0, b_fp, 0.0),
        );
        (proj, z_cap)
    } else {
        (
            perspective_rh_zero_to_one(fp_fov_rad, aspect, near, far),
            1.0,
        )
    };

    let first_person_view_projection = first_person_projection * world_to_view;

    // Linear UE 5.9 `WorldToFirstPerson` / `FirstPersonToWorld` in right-handed camera space.
    let scale_vec = Vec3::new(
        fov_correction_factor * fp_scale,
        fov_correction_factor * fp_scale,
        fp_scale,
    );
    let inv_scale_vec = Vec3::new(1.0 / scale_vec.x, 1.0 / scale_vec.y, 1.0 / scale_vec.z);
    let world_to_first_person = view_to_world * Mat4::from_scale(scale_vec) * world_to_view;
    let first_person_to_world = view_to_world * Mat4::from_scale(inv_scale_vec) * world_to_view;

    FirstPersonViewMatrices {
        world_to_view,
        view_to_world,
        world_projection,
        world_view_projection,
        first_person_projection,
        first_person_view_projection,
        world_to_first_person,
        first_person_to_world,
        fov_correction_factor,
        first_person_scale: fp_scale,
        max_fp_ndc_z,
        near_plane: near,
        far_plane: far,
        fp_depth_range,
        viewmodel_far,
        shadow_normal_bias: sanitize_f32(config.shadow_normal_bias, 0.005).max(0.0),
        enable_depth_compression: config.enable_depth_compression,
    }
}

/// Transforms a viewmodel vertex into anti-clip first-person projection & depth-compressed space
/// while preserving exact world-space lighting & shadow ray geometry.
#[must_use]
pub fn transform_viewmodel_vertex_anti_clip(
    matrices: &FirstPersonViewMatrices,
    world_pos: Vec3,
    world_normal: Vec3,
    interpolation_alpha: f32,
) -> FirstPersonVertexOutput {
    let alpha = safe_clamp_f32(interpolation_alpha, 0.0, 1.0, 1.0);
    let world_pos = sanitize_vec3(world_pos, Vec3::ZERO);
    let near = sanitize_f32(matrices.near_plane, 0.05).max(1e-4);
    let far = sanitize_f32(matrices.far_plane, 1000.0).max(near + 1.0);
    let fp_depth_range = sanitize_f32(matrices.fp_depth_range, 0.20).max(1e-3);
    let viewmodel_far = sanitize_f32(matrices.viewmodel_far, 10.0).max(near + fp_depth_range);
    let fov_corr = sanitize_f32(matrices.fov_correction_factor, 1.0).max(1e-4);
    let shadow_bias = sanitize_f32(matrices.shadow_normal_bias, 0.005).max(0.0);

    let view_pos = sanitize_vec3(
        matrices.world_to_view.transform_point3(world_pos),
        Vec3::ZERO,
    );
    let orig_depth = (-view_pos.z).max(near);
    let clamped_depth = orig_depth.min(viewmodel_far);
    let clamped_view_pos = Vec3::new(view_pos.x, view_pos.y, -clamped_depth);

    let fp_clip_full = matrices.first_person_projection * clamped_view_pos.extend(1.0);
    let fp_ndc_full = if fp_clip_full.is_finite() && fp_clip_full.w.abs() > 1e-6 {
        sanitize_vec3(fp_clip_full.truncate() / fp_clip_full.w, Vec3::ZERO)
    } else {
        Vec3::ZERO
    };

    // Recover effective world-equivalent camera depth corresponding to `fp_ndc_full.z`.
    let effective_depth = if matrices.enable_depth_compression {
        let a_world = far / (far - near);
        let denom = (1.0 - (fp_ndc_full.z / a_world)).max(1e-5);
        safe_clamp_f32(near / denom, near, near + fp_depth_range, near)
    } else {
        orig_depth
    };

    let radial_scale = fov_corr * (effective_depth / clamped_depth.max(1e-4));
    let anti_clip_view_full = sanitize_vec3(
        Vec3::new(
            view_pos.x * radial_scale,
            view_pos.y * radial_scale,
            -effective_depth,
        ),
        Vec3::new(0.0, 0.0, -near),
    );

    let (clip_position, ndc_position, final_view_pos) = if (alpha - 1.0).abs() <= 1e-6 {
        (fp_clip_full, fp_ndc_full, anti_clip_view_full)
    } else if alpha <= 1e-6 {
        let world_clip = matrices.world_projection * view_pos.extend(1.0);
        let world_ndc = if world_clip.is_finite() && world_clip.w.abs() > 1e-6 {
            sanitize_vec3(world_clip.truncate() / world_clip.w, Vec3::ZERO)
        } else {
            Vec3::ZERO
        };
        (world_clip, world_ndc, view_pos)
    } else {
        let blended_view = view_pos.lerp(anti_clip_view_full, alpha);
        let blended_clip = matrices.world_projection * blended_view.extend(1.0);
        let blended_ndc = if blended_clip.is_finite() && blended_clip.w.abs() > 1e-6 {
            sanitize_vec3(blended_clip.truncate() / blended_clip.w, Vec3::ZERO)
        } else {
            Vec3::ZERO
        };
        (blended_clip, blended_ndc, blended_view)
    };

    let clip_position = if clip_position.is_finite() {
        clip_position
    } else {
        Vec4::ZERO
    };
    let anti_clip_world_position = sanitize_vec3(
        matrices.view_to_world.transform_point3(final_view_pos),
        world_pos,
    );
    let lighting_world_normal = safe_normalize_vec3(world_normal, Vec3::Y);
    let shadow_ray_origin =
        sanitize_vec3(world_pos + lighting_world_normal * shadow_bias, world_pos);

    FirstPersonVertexOutput {
        clip_position,
        ndc_position,
        anti_clip_view_position: final_view_pos,
        anti_clip_world_position,
        lighting_world_position: world_pos,
        lighting_world_normal,
        shadow_ray_origin,
        effective_camera_depth: sanitize_f32(-final_view_pos.z, near),
    }
}

/// Axis-aligned bounding box used for per-view first-person primitive bounds aggregation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FirstPersonAabb {
    #[serde(with = "crate::serde_vec3")]
    pub min: Vec3,
    #[serde(with = "crate::serde_vec3")]
    pub max: Vec3,
}

impl FirstPersonAabb {
    #[must_use]
    pub fn from_min_max(min: Vec3, max: Vec3) -> Self {
        let min = sanitize_vec3(min, Vec3::ZERO);
        let max = sanitize_vec3(max, min);
        Self {
            min: min.min(max),
            max: min.max(max),
        }
    }

    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self {
            min: sanitize_vec3(self.min, Vec3::ZERO).min(sanitize_vec3(other.min, Vec3::ZERO)),
            max: sanitize_vec3(self.max, Vec3::ZERO).max(sanitize_vec3(other.max, Vec3::ZERO)),
        }
    }

    /// Transforms all 8 AABB corners by `mat` and returns the enclosing world AABB.
    #[must_use]
    pub fn transform_by(self, mat: Mat4) -> Self {
        let min = sanitize_vec3(self.min, Vec3::ZERO);
        let max = sanitize_vec3(self.max, min);
        let corners = [
            Vec3::new(min.x, min.y, min.z),
            Vec3::new(max.x, min.y, min.z),
            Vec3::new(min.x, max.y, min.z),
            Vec3::new(max.x, max.y, min.z),
            Vec3::new(min.x, min.y, max.z),
            Vec3::new(max.x, min.y, max.z),
            Vec3::new(min.x, max.y, max.z),
            Vec3::new(max.x, max.y, max.z),
        ];
        let mut tmin = Vec3::splat(f32::INFINITY);
        let mut tmax = Vec3::splat(f32::NEG_INFINITY);
        for c in corners {
            let tc = sanitize_vec3(mat.transform_point3(c), Vec3::ZERO);
            tmin = tmin.min(tc);
            tmax = tmax.max(tc);
        }
        Self {
            min: sanitize_vec3(tmin, Vec3::ZERO),
            max: sanitize_vec3(tmax, Vec3::ZERO),
        }
    }
}

/// Registered primitive bounds entry tracked by [`FirstPersonSceneCollector`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FirstPersonSceneEntry {
    pub primitive_id: u64,
    pub tag: FirstPersonPrimitiveTag,
    pub world_bounds: FirstPersonAabb,
    pub visible_in_primary_view: bool,
}

/// Per-view collective bounds (`Mirrors FFirstPersonViewBounds`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FirstPersonViewBounds {
    pub first_person_bounds: Option<FirstPersonAabb>,
    pub world_space_representation_bounds: Option<FirstPersonAabb>,
    pub has_first_person_primitives: bool,
    pub has_world_space_representation_primitives: bool,
}

/// Dense primitive collector & conservative per-view bounds builder
/// (`Mirrors FFirstPersonSceneExtension`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FirstPersonSceneCollector {
    pub entries: Vec<FirstPersonSceneEntry>,
}

impl FirstPersonSceneCollector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register_primitive(
        &mut self,
        primitive_id: u64,
        tag: FirstPersonPrimitiveTag,
        world_bounds: FirstPersonAabb,
    ) {
        let visible_in_primary_view = !matches!(
            tag,
            FirstPersonPrimitiveTag::FirstPersonWorldSpaceRepresentation
        );
        if let Some(existing) = self
            .entries
            .iter_mut()
            .find(|e| e.primitive_id == primitive_id)
        {
            existing.tag = tag;
            existing.world_bounds = world_bounds;
            existing.visible_in_primary_view = visible_in_primary_view;
        } else {
            self.entries.push(FirstPersonSceneEntry {
                primitive_id,
                tag,
                world_bounds,
                visible_in_primary_view,
            });
        }
    }

    pub fn unregister_primitive(&mut self, primitive_id: u64) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.primitive_id != primitive_id);
        self.entries.len() != before
    }

    /// Computes conservative union bounds for self-shadowing and raytraced reflection culling
    /// (`Mirrors FFirstPersonSceneExtensionRenderer::UpdateViewData`).
    #[must_use]
    pub fn compute_view_bounds(&self, matrices: &FirstPersonViewMatrices) -> FirstPersonViewBounds {
        let mut out = FirstPersonViewBounds::default();

        for entry in &self.entries {
            match entry.tag {
                FirstPersonPrimitiveTag::None => {}
                FirstPersonPrimitiveTag::FirstPersonViewmodel { .. } => {
                    // Conservative union of world bounds and WorldToFirstPerson-transformed bounds.
                    let fp_transformed = entry
                        .world_bounds
                        .transform_by(matrices.world_to_first_person);
                    let conservative = entry.world_bounds.union(fp_transformed);
                    out.first_person_bounds = Some(match out.first_person_bounds {
                        Some(acc) => acc.union(conservative),
                        None => conservative,
                    });
                    out.has_first_person_primitives = true;
                }
                FirstPersonPrimitiveTag::FirstPersonWorldSpaceRepresentation => {
                    out.world_space_representation_bounds =
                        Some(match out.world_space_representation_bounds {
                            Some(acc) => acc.union(entry.world_bounds),
                            None => entry.world_bounds,
                        });
                    out.has_world_space_representation_primitives = true;
                }
            }
        }

        out
    }

    /// Canonical 64-bit FNV-1a digest over all registered scene entries.
    #[must_use]
    pub fn state_digest(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u64(self.entries.len() as u64);
        for entry in &self.entries {
            h.write_u64(entry.primitive_id);
            match entry.tag {
                FirstPersonPrimitiveTag::None => h.write_u8(0),
                FirstPersonPrimitiveTag::FirstPersonViewmodel {
                    interpolation_alpha,
                } => {
                    h.write_u8(1);
                    h.write_f32(interpolation_alpha);
                }
                FirstPersonPrimitiveTag::FirstPersonWorldSpaceRepresentation => h.write_u8(2),
            }
            h.write_vec3(entry.world_bounds.min);
            h.write_vec3(entry.world_bounds.max);
            h.write_bool(entry.visible_in_primary_view);
        }
        h.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniper_barrel_at_1_2m_projects_strictly_inside_0_3m_wall() {
        let cfg = FirstPersonRenderConfig::default();
        let cam = CameraFramePose::default(); // origin, looking down -Z
        let mats = evaluate_first_person_view_projection(&cfg, &cam);

        // Wall is 0.30 m ahead of camera along -Z; sniper barrel tip is 1.20 m ahead.
        let wall_world = Vec3::new(0.0, 0.0, -0.30);
        let barrel_tip_world = Vec3::new(0.08, -0.05, -1.20);
        let hand_near_world = Vec3::new(-0.04, -0.06, -0.06);

        let wall_ndc = mats.project_world_point_ndc(wall_world);
        let barrel_out =
            transform_viewmodel_vertex_anti_clip(&mats, barrel_tip_world, Vec3::Y, 1.0);
        let hand_out = transform_viewmodel_vertex_anti_clip(&mats, hand_near_world, Vec3::Y, 1.0);

        // Sniper barrel renders strictly closer in NDC depth than the 0.3m wall!
        assert!(
            barrel_out.ndc_position.z < wall_ndc.z,
            "expected z_ndc_fp ({}) < z_ndc_wall ({})",
            barrel_out.ndc_position.z,
            wall_ndc.z
        );
        // Effective camera depth stays strictly inside [near, near + fp_depth_range].
        assert!(barrel_out.effective_camera_depth >= cfg.near_plane - 1e-5);
        assert!(
            barrel_out.effective_camera_depth <= cfg.near_plane + cfg.fp_depth_range + 1e-5,
            "barrel depth {} exceeded ceiling {}",
            barrel_out.effective_camera_depth,
            cfg.near_plane + cfg.fp_depth_range
        );
        // Near-camera hands never clip behind near_plane (z_ndc >= 0).
        assert!(hand_out.ndc_position.z >= 0.0);
        assert!(hand_out.ndc_position.z < barrel_out.ndc_position.z);
    }

    #[test]
    fn weapon_screen_size_is_invariant_across_world_fov_75_to_120() {
        let cam = CameraFramePose::from_forward_up(
            Vec3::new(3.0, 1.7, 5.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::Y,
        );
        let rot = cam.rotation;
        let weapon_left = cam.position + rot * Vec3::new(-0.15, 0.05, -0.80);
        let weapon_right = cam.position + rot * Vec3::new(0.15, -0.10, -0.80);

        let mut widths = Vec::new();
        let mut heights = Vec::new();
        for world_fov in [75.0_f32, 90.0, 105.0, 120.0] {
            let cfg = FirstPersonRenderConfig {
                world_fov_y_deg: world_fov,
                first_person_fov_y_deg: 65.0,
                ..FirstPersonRenderConfig::default()
            };
            let mats = evaluate_first_person_view_projection(&cfg, &cam);
            let out_l = transform_viewmodel_vertex_anti_clip(&mats, weapon_left, Vec3::Y, 1.0);
            let out_r = transform_viewmodel_vertex_anti_clip(&mats, weapon_right, Vec3::Y, 1.0);
            widths.push((out_r.ndc_position.x - out_l.ndc_position.x).abs());
            heights.push((out_l.ndc_position.y - out_r.ndc_position.y).abs());
        }

        for i in 1..widths.len() {
            assert!(
                (widths[i] - widths[0]).abs() < 1e-5,
                "weapon NDC width drifted across FOVs: {:?}",
                widths
            );
            assert!(
                (heights[i] - heights[0]).abs() < 1e-5,
                "weapon NDC height drifted across FOVs: {:?}",
                heights
            );
        }
    }

    #[test]
    fn matrices_are_finite_and_invertible_for_arbitrary_camera_poses() {
        let cfg = FirstPersonRenderConfig {
            world_fov_y_deg: 110.0,
            first_person_fov_y_deg: 60.0,
            ..FirstPersonRenderConfig::default()
        };
        let cam = CameraFramePose::from_forward_up(
            Vec3::new(12.5, 4.2, -9.0),
            Vec3::new(0.6, -0.25, -0.75),
            Vec3::Y,
        );
        let mats = evaluate_first_person_view_projection(&cfg, &cam);
        assert!(mats.is_finite_and_invertible());

        // Check M * M^-1 == I for first_person_view_projection and world_to_first_person.
        let prod_fp =
            mats.first_person_view_projection * mats.first_person_view_projection.inverse();
        let prod_w2fp = mats.world_to_first_person * mats.first_person_to_world;
        for col in 0..4 {
            for row in 0..4 {
                let expected = if col == row { 1.0 } else { 0.0 };
                assert!(
                    (prod_fp.col(col)[row] - expected).abs() < 1e-3,
                    "fp_vp inverse mismatch at ({col}, {row})"
                );
                assert!(
                    (prod_w2fp.col(col)[row] - expected).abs() < 1e-3,
                    "w2fp inverse mismatch at ({col}, {row})"
                );
            }
        }
    }

    #[test]
    fn anti_clip_world_pos_matches_fp_projection_ndc_and_preserves_lighting_rays() {
        let cfg = FirstPersonRenderConfig {
            world_fov_y_deg: 105.0,
            first_person_fov_y_deg: 65.0,
            ..FirstPersonRenderConfig::default()
        };
        let cam = CameraFramePose::from_forward_up(
            Vec3::new(-4.0, 2.0, 8.0),
            Vec3::new(0.3, 0.0, -1.0),
            Vec3::Y,
        );
        let mats = evaluate_first_person_view_projection(&cfg, &cam);

        let vertex_world = cam.position + cam.rotation * Vec3::new(0.12, -0.08, -0.95);
        let normal_world = Vec3::new(1.0, 2.0, 1.0);
        let out = transform_viewmodel_vertex_anti_clip(&mats, vertex_world, normal_world, 1.0);

        // Projecting `anti_clip_world_position` through the standard world pipeline produces the exact same NDC!
        let single_pass_ndc = mats.project_world_point_ndc(out.anti_clip_world_position);
        assert!((single_pass_ndc - out.ndc_position).length() < 1e-4);

        // Lighting position and normal remain in exact unmodified world space.
        assert_eq!(out.lighting_world_position, vertex_world);
        assert!((out.lighting_world_normal - normal_world.normalize()).length() < 1e-6);
        assert!(
            (out.shadow_ray_origin
                - (vertex_world + normal_world.normalize() * cfg.shadow_normal_bias))
                .length()
                < 1e-6
        );
    }

    #[test]
    fn interpolation_alpha_blends_smoothly_between_world_and_first_person() {
        let cfg = FirstPersonRenderConfig {
            world_fov_y_deg: 110.0,
            first_person_fov_y_deg: 65.0,
            ..FirstPersonRenderConfig::default()
        };
        let cam = CameraFramePose::default();
        let mats = evaluate_first_person_view_projection(&cfg, &cam);
        let p = Vec3::new(0.2, -0.1, -1.2);

        let out_world = transform_viewmodel_vertex_anti_clip(&mats, p, Vec3::Y, 0.0);
        let out_mid = transform_viewmodel_vertex_anti_clip(&mats, p, Vec3::Y, 0.5);
        let out_fp = transform_viewmodel_vertex_anti_clip(&mats, p, Vec3::Y, 1.0);

        assert!((out_world.ndc_position - mats.project_world_point_ndc(p)).length() < 1e-5);
        assert!(out_fp.ndc_position.z < out_mid.ndc_position.z);
        assert!(out_mid.ndc_position.z < out_world.ndc_position.z);
        assert!(out_fp.ndc_position.x.abs() > out_world.ndc_position.x.abs());
    }

    #[test]
    fn scene_collector_tracks_fp_and_world_space_representation_bounds() {
        let cfg = FirstPersonRenderConfig::default();
        let cam = CameraFramePose::default();
        let mats = evaluate_first_person_view_projection(&cfg, &cam);

        let mut collector = FirstPersonSceneCollector::new();
        collector.register_primitive(
            1,
            FirstPersonPrimitiveTag::FirstPersonViewmodel {
                interpolation_alpha: 1.0,
            },
            FirstPersonAabb::from_min_max(Vec3::new(-0.2, -0.3, -1.2), Vec3::new(0.2, 0.1, -0.2)),
        );
        collector.register_primitive(
            2,
            FirstPersonPrimitiveTag::FirstPersonWorldSpaceRepresentation,
            FirstPersonAabb::from_min_max(Vec3::new(-0.3, -0.5, -1.3), Vec3::new(0.3, 0.3, 0.1)),
        );
        assert!(collector.entries[0].visible_in_primary_view);
        assert!(!collector.entries[1].visible_in_primary_view);

        let bounds = collector.compute_view_bounds(&mats);
        assert!(bounds.has_first_person_primitives);
        assert!(bounds.has_world_space_representation_primitives);
        let fp_b = bounds.first_person_bounds.unwrap();
        assert!(fp_b.min.z <= -1.2 + 1e-5);
        assert!(fp_b.max.z >= -0.2 * cfg.first_person_scale - 1e-5);

        assert!(collector.unregister_primitive(2));
        let bounds_after = collector.compute_view_bounds(&mats);
        assert!(!bounds_after.has_world_space_representation_primitives);
    }

    #[test]
    fn feel_spec_knobs_and_serde_traits_verified() {
        fn assert_serde<T: Serialize + for<'de> Deserialize<'de>>() {}
        assert_serde::<FirstPersonRenderConfig>();
        assert_serde::<FirstPersonViewMatrices>();
        assert_serde::<FirstPersonVertexOutput>();
        assert_serde::<FirstPersonSceneCollector>();

        let mut cfg = FirstPersonRenderConfig::default();
        let knobs = cfg.feel_specs();
        assert_eq!(knobs.len(), 4);
        cfg.apply_feel_knob("fp_scene.world_fov_y_deg", 120.0)
            .unwrap();
        cfg.apply_feel_knob("fp_scene.first_person_fov_y_deg", 60.0)
            .unwrap();
        cfg.apply_feel_knob("fp_scene.fp_depth_range", 0.15)
            .unwrap();
        cfg.apply_feel_knob("fp_scene.first_person_scale", 0.25)
            .unwrap();
        assert!(cfg.apply_feel_knob("fp_scene.unknown", 1.0).is_err());
        assert!((cfg.fp_depth_range - 0.15).abs() < 1e-6);
    }

    #[test]
    fn disabling_depth_compression_allows_wall_clip_while_enabling_prevents_it() {
        let cam = CameraFramePose::default();
        let wall_world = Vec3::new(0.0, 0.0, -0.30);
        let barrel_world = Vec3::new(0.0, 0.0, -1.20);

        let no_compress = FirstPersonRenderConfig {
            enable_depth_compression: false,
            ..FirstPersonRenderConfig::default()
        };
        let mats_raw = evaluate_first_person_view_projection(&no_compress, &cam);
        let wall_ndc_raw = mats_raw.project_world_point_ndc(wall_world);
        let barrel_raw =
            transform_viewmodel_vertex_anti_clip(&mats_raw, barrel_world, Vec3::Y, 1.0);
        assert!(barrel_raw.ndc_position.z > wall_ndc_raw.z);

        let compressed = FirstPersonRenderConfig {
            enable_depth_compression: true,
            ..FirstPersonRenderConfig::default()
        };
        let mats_fp = evaluate_first_person_view_projection(&compressed, &cam);
        let barrel_fp = transform_viewmodel_vertex_anti_clip(&mats_fp, barrel_world, Vec3::Y, 1.0);
        assert!(barrel_fp.ndc_position.z < wall_ndc_raw.z);
    }
}
