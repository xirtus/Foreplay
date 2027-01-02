//! OpenXR-Grade `XRServer`, `XRInterface`, Stereo Projection, VRS Foveation,
//! 26-Joint Hand Tracking, and `InputMap` / Haptic Bridge (`foreplay-platform::xr_server`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Mirrors Godot 4 `XRServer` / `XRInterface` / `OpenXRInterface` / `XRHandTracker`
//! (`servers/xr/`, `modules/openxr/`) in clean-room pure Rust with zero external math crates:
//! - [`XRServer`] & [`XRInterface`]: tracking origins ([`TrackingOrigin`]), reference frame
//!   recentering (`center_on_hmd`), `world_scale` management, and kinematic SO(3) [`XRPose`] prediction.
//! - Asymmetric off-axis stereo projection ([`XrEye`], [`XrFov`], [`compute_eye_view_proj`]),
//!   IPD scaling, and eye-gaze VRS foveation ([`FoveationProfile`], [`FoveationMask`]).
//! - 26-joint [`XRHandTracker`] OpenXR skeleton layout with finger curl, pinch, grip,
//!   and tracking confidence metrics.
//! - OpenXR [`XrActionSet`] & [`XrInteractionProfile`] bindings bridged directly to
//!   [`crate::input_map::InputMap`] / [`crate::input_map::InputServer`] plus a timed [`XrHapticPulse`] queue.

use crate::gamepad_gilrs::RumbleEffect;
use crate::input_map::{
    GamepadAxisId, GamepadButtonId, InputEvent, InputMap, InputServer, InputTrigger,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use thiserror::Error;

/// Default virtual gamepad ID used when feeding left-hand XR bindings into [`InputServer`].
pub const XR_PAD_LEFT: u32 = 100;
/// Default virtual gamepad ID used when feeding right-hand XR bindings into [`InputServer`].
pub const XR_PAD_RIGHT: u32 = 101;
/// Number of joints in the OpenXR `XR_EXT_hand_tracking` skeleton (`0..26`).
pub const XR_HAND_JOINT_COUNT: usize = 26;

/// Errors raised by [`XRServer`], [`XRInterface`], and [`XrRuntimeBackend`] operations.
#[derive(Error, Clone, PartialEq, Debug)]
pub enum XrError {
    #[error("XR interface '{0}' is not registered")]
    InterfaceNotFound(String),
    #[error("XR interface '{0}' failed to initialize: {1}")]
    InitializationFailed(String, String),
    #[error("invalid XR world scale {0}; must be finite and > 0")]
    InvalidWorldScale(f32),
    #[error("invalid XR IPD {0} meters; must be finite and >= 0")]
    InvalidIpd(f32),
    #[error("invalid XR haptic pulse parameters: {0}")]
    InvalidHaptic(String),
    #[error("unknown XR action set '{0}' or action '{1}'")]
    UnknownAction(String, String),
    #[error("live OpenXR runtime backend is unbound; attach a live OpenXR implementation")]
    UnboundOpenXrRuntime,
    #[error("live OpenXR runtime is unsupported on host target {0:?}")]
    UnsupportedHost(crate::HostTarget),
    #[error("invalid XR view index {view_index}; valid range is 0..{view_count}")]
    ViewIndexOutOfRange { view_index: usize, view_count: usize },
    #[error("malformed XR pose: {0}")]
    MalformedPose(&'static str),
    #[error("malformed XR frame input: {0}")]
    MalformedFrameInput(&'static str),
}

// ============================================================================
// Pure-Rust 3D Math Helpers (Right-Handed Y-Up, Quat [x, y, z, w])
// ============================================================================

#[inline]
fn vec3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_scale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_len(v: [f32; 3]) -> f32 {
    vec3_dot(v, v).sqrt()
}

#[inline]
fn vec3_normalize(v: [f32; 3]) -> [f32; 3] {
    let len = vec3_len(v);
    if len > 1e-7 && len.is_finite() {
        vec3_scale(v, 1.0 / len)
    } else {
        [0.0, 0.0, 0.0]
    }
}

#[inline]
fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    if !q.iter().all(|c| c.is_finite()) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if len_sq <= 1e-12 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        let inv = 1.0 / len_sq.sqrt();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    }
}

#[inline]
fn quat_conjugate(q: [f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

#[inline]
fn quat_mul(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline]
fn quat_rotate_vec3(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qn = quat_normalize(q);
    let qv = [qn[0], qn[1], qn[2]];
    let t = vec3_scale(vec3_cross(qv, v), 2.0);
    vec3_add(v, vec3_add(vec3_scale(t, qn[3]), vec3_cross(qv, t)))
}

#[inline]
fn quat_from_axis_angle(axis: [f32; 3], angle_rad: f32) -> [f32; 4] {
    let norm = vec3_normalize(axis);
    if vec3_len(norm) <= 1e-7 || !angle_rad.is_finite() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let half = angle_rad * 0.5;
    let (s, c) = half.sin_cos();
    quat_normalize([norm[0] * s, norm[1] * s, norm[2] * s, c])
}

/// SO(3) exponential map from angular rotation vector `omega_dt` (rad).
#[inline]
fn quat_from_rotation_vector(rot_vec: [f32; 3]) -> [f32; 4] {
    let angle = vec3_len(rot_vec);
    if !angle.is_finite() || angle <= 1e-7 {
        quat_normalize([0.5 * rot_vec[0], 0.5 * rot_vec[1], 0.5 * rot_vec[2], 1.0])
    } else {
        quat_from_axis_angle(vec3_scale(rot_vec, 1.0 / angle), angle)
    }
}

/// Column-major 4x4 matrix multiply `a * b`.
#[must_use]
pub fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0_f32; 4]; 4];
    for (col_idx, out_col) in out.iter_mut().enumerate() {
        let b_col = b[col_idx];
        for row_idx in 0..4 {
            out_col[row_idx] = a[0][row_idx] * b_col[0]
                + a[1][row_idx] * b_col[1]
                + a[2][row_idx] * b_col[2]
                + a[3][row_idx] * b_col[3];
        }
    }
    out
}

/// Transforms a 3D point by a column-major 4x4 matrix (`w = 1.0`).
#[must_use]
pub fn mat4_transform_point(m: [[f32; 4]; 4], p: [f32; 3]) -> [f32; 4] {
    [
        m[0][0] * p[0] + m[1][0] * p[1] + m[2][0] * p[2] + m[3][0],
        m[0][1] * p[0] + m[1][1] * p[1] + m[2][1] * p[2] + m[3][1],
        m[0][2] * p[0] + m[1][2] * p[1] + m[2][2] * p[2] + m[3][2],
        m[0][3] * p[0] + m[1][3] * p[1] + m[2][3] * p[2] + m[3][3],
    ]
}

// ============================================================================
// Part 1: Transforms, Tracking Origins & Kinematic XRPose Prediction
// ============================================================================

/// Rigid 3D transform (`position` + unit quaternion `orientation [x, y, z, w]`).
///
/// Matches OpenXR `XrPosef` and `foreplay-ir` conventions in right-handed Y-up space.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XrTransform {
    pub position: [f32; 3],
    pub orientation: [f32; 4],
}

impl Default for XrTransform {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl XrTransform {
    /// Identity rigid transform at the origin.
    pub const IDENTITY: Self = Self {
        position: [0.0, 0.0, 0.0],
        orientation: [0.0, 0.0, 0.0, 1.0],
    };

    /// Creates a new rigid transform with normalized quaternion orientation.
    #[must_use]
    pub fn new(position: [f32; 3], orientation: [f32; 4]) -> Self {
        Self {
            position,
            orientation: quat_normalize(orientation),
        }
    }

    /// Creates a transform rotated about world +Y by `yaw_rad` at `position`.
    #[must_use]
    pub fn from_position_yaw(position: [f32; 3], yaw_rad: f32) -> Self {
        Self::new(position, quat_from_axis_angle([0.0, 1.0, 0.0], yaw_rad))
    }

    /// Composes `self * child` (`self` followed by `child` in `self`'s local space).
    #[must_use]
    pub fn mul(&self, child: &Self) -> Self {
        Self {
            position: vec3_add(
                self.position,
                quat_rotate_vec3(self.orientation, child.position),
            ),
            orientation: quat_normalize(quat_mul(self.orientation, child.orientation)),
        }
    }

    /// Transforms a point from local space into parent/world space.
    #[must_use]
    pub fn transform_point(&self, local_point: [f32; 3]) -> [f32; 3] {
        vec3_add(
            self.position,
            quat_rotate_vec3(self.orientation, local_point),
        )
    }

    /// Transforms a vector/direction without translation.
    #[must_use]
    pub fn transform_vector(&self, local_dir: [f32; 3]) -> [f32; 3] {
        quat_rotate_vec3(self.orientation, local_dir)
    }

    /// Rigid inverse transform.
    #[must_use]
    pub fn inverse(&self) -> Self {
        let inv_q = quat_conjugate(quat_normalize(self.orientation));
        let inv_p = quat_rotate_vec3(inv_q, vec3_scale(self.position, -1.0));
        Self {
            position: inv_p,
            orientation: inv_q,
        }
    }

    /// Converts to a column-major 4x4 world matrix.
    #[must_use]
    pub fn to_mat4(&self) -> [[f32; 4]; 4] {
        let x = quat_rotate_vec3(self.orientation, [1.0, 0.0, 0.0]);
        let y = quat_rotate_vec3(self.orientation, [0.0, 1.0, 0.0]);
        let z = quat_rotate_vec3(self.orientation, [0.0, 0.0, 1.0]);
        [
            [x[0], x[1], x[2], 0.0],
            [y[0], y[1], y[2], 0.0],
            [z[0], z[1], z[2], 0.0],
            [self.position[0], self.position[1], self.position[2], 1.0],
        ]
    }

    /// Converts directly to the inverse rigid view matrix (`world -> local/eye space`).
    #[must_use]
    pub fn to_view_matrix(&self) -> [[f32; 4]; 4] {
        self.inverse().to_mat4()
    }
}

/// Tracking coordinate space origin mode.
///
/// Mirrors `XRServer::TrackingType` / OpenXR `XrReferenceSpaceType` (`servers/xr/xr_server.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum TrackingOrigin {
    /// Fixed room-scale floor origin (`STAGE`).
    #[default]
    Stage,
    /// Recentered floor-level standing/seated origin (`LOCAL_FLOOR`).
    LocalFloor,
    /// Head-level seated origin (`LOCAL` / `VIEW`).
    Eye,
    /// Room-scale origin constrained by a calibrated guardian play-area polygon/bounds.
    Bounded,
}

/// Tracking confidence level reported by the XR runtime for a pose.
///
/// Mirrors `XRPose::TrackingConfidence` (`servers/xr/xr_pose.h`).
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default, Serialize, Deserialize,
)]
pub enum XrTrackingConfidence {
    #[default]
    None,
    Low,
    High,
}

/// Tracked 6-DoF XR pose with linear/angular velocities and accelerations for frame prediction.
///
/// Mirrors `XRPose` (`servers/xr/xr_pose.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XRPose {
    pub name: String,
    pub transform: XrTransform,
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub linear_acceleration: [f32; 3],
    pub angular_acceleration: [f32; 3],
    pub confidence: XrTrackingConfidence,
    pub has_tracking_data: bool,
}

/// Idiomatic alias matching OpenXR naming alongside [`XRPose`].
pub type XrPose = XRPose;

impl Default for XRPose {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            transform: XrTransform::IDENTITY,
            linear_velocity: [0.0, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.0],
            linear_acceleration: [0.0, 0.0, 0.0],
            angular_acceleration: [0.0, 0.0, 0.0],
            confidence: XrTrackingConfidence::None,
            has_tracking_data: false,
        }
    }
}

impl XRPose {
    /// Creates a tracked pose with zero velocities.
    #[must_use]
    pub fn from_transform(name: impl Into<String>, transform: XrTransform) -> Self {
        Self {
            name: name.into(),
            transform,
            confidence: XrTrackingConfidence::High,
            has_tracking_data: true,
            ..Self::default()
        }
    }

    /// Extrapolates pose forward by `lead_time_sec` (display-to-photon latency compensation).
    ///
    /// Integrates position via `p + v*dt + 0.5*a*dt^2` and orientation via exact SO(3)
    /// exponential map `exp((omega * dt + 0.5 * alpha * dt^2)) * orientation`.
    /// Non-finite inputs are sanitized so `NaN`/`±Inf` never leak into predicted transforms.
    #[must_use]
    pub fn predict_pose(&self, lead_time_sec: f32) -> Self {
        let base_pos = sanitize_vec3(self.transform.position);
        let base_rot = quat_normalize(self.transform.orientation);
        let lin_vel = sanitize_vec3(self.linear_velocity);
        let ang_vel = sanitize_vec3(self.angular_velocity);
        let lin_acc = sanitize_vec3(self.linear_acceleration);
        let ang_acc = sanitize_vec3(self.angular_acceleration);

        if !lead_time_sec.is_finite() || lead_time_sec <= 0.0 {
            return Self {
                name: self.name.clone(),
                transform: XrTransform::new(base_pos, base_rot),
                linear_velocity: lin_vel,
                angular_velocity: ang_vel,
                linear_acceleration: lin_acc,
                angular_acceleration: ang_acc,
                confidence: self.confidence,
                has_tracking_data: self.has_tracking_data,
            };
        }
        let dt = lead_time_sec.clamp(0.0, 1.0);
        let half_dt2 = 0.5 * dt * dt;

        let disp = vec3_add(vec3_scale(lin_vel, dt), vec3_scale(lin_acc, half_dt2));
        let pred_pos = sanitize_vec3(vec3_add(base_pos, disp));
        let pred_lin_vel = sanitize_vec3(vec3_add(lin_vel, vec3_scale(lin_acc, dt)));

        let rot_vec = sanitize_vec3(vec3_add(
            vec3_scale(ang_vel, dt),
            vec3_scale(ang_acc, half_dt2),
        ));
        let delta_q = quat_from_rotation_vector(rot_vec);
        let pred_rot = quat_normalize(quat_mul(delta_q, base_rot));
        let pred_ang_vel = sanitize_vec3(vec3_add(ang_vel, vec3_scale(ang_acc, dt)));

        Self {
            name: self.name.clone(),
            transform: XrTransform::new(pred_pos, pred_rot),
            linear_velocity: pred_lin_vel,
            angular_velocity: pred_ang_vel,
            linear_acceleration: lin_acc,
            angular_acceleration: ang_acc,
            confidence: self.confidence,
            has_tracking_data: self.has_tracking_data,
        }
    }
}

#[inline]
fn sanitize_vec3(v: [f32; 3]) -> [f32; 3] {
    [
        if v[0].is_finite() { v[0] } else { 0.0 },
        if v[1].is_finite() { v[1] } else { 0.0 },
        if v[2].is_finite() { v[2] } else { 0.0 },
    ]
}

/// Handedness side identifier for XR controllers, hand trackers, and haptics.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum XrHandSide {
    Left,
    Right,
}

impl XrHandSide {
    #[must_use]
    pub const fn default_pad_id(self) -> u32 {
        match self {
            Self::Left => XR_PAD_LEFT,
            Self::Right => XR_PAD_RIGHT,
        }
    }

    #[must_use]
    pub const fn user_path(self) -> &'static str {
        match self {
            Self::Left => "/user/hand/left",
            Self::Right => "/user/hand/right",
        }
    }
}

/// Category of an [`XRTracker`] managed by [`XRServer`].
///
/// Mirrors `XRTracker::Type` (`servers/xr/xr_tracker.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum XrTrackerKind {
    Head,
    Controller(XrHandSide),
    Hand(XrHandSide),
    Generic(u32),
}

/// Positional/controller tracker managed by [`XRServer`].
///
/// Mirrors `XRPositionalTracker` (`servers/xr/xr_positional_tracker.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XRTracker {
    pub name: String,
    pub kind: XrTrackerKind,
    pub hand: Option<XrHandSide>,
    pub description: String,
    pub interaction_profile: Option<String>,
    pub poses: BTreeMap<String, XRPose>,
}

impl XRTracker {
    #[must_use]
    pub fn new(name: impl Into<String>, kind: XrTrackerKind) -> Self {
        let hand = match kind {
            XrTrackerKind::Controller(h) | XrTrackerKind::Hand(h) => Some(h),
            XrTrackerKind::Head | XrTrackerKind::Generic(_) => None,
        };
        Self {
            name: name.into(),
            kind,
            hand,
            description: String::new(),
            interaction_profile: None,
            poses: BTreeMap::new(),
        }
    }

    pub fn set_pose(&mut self, pose_name: impl Into<String>, pose: XRPose) {
        self.poses.insert(pose_name.into(), pose);
    }

    #[must_use]
    pub fn get_pose(&self, pose_name: &str) -> Option<&XRPose> {
        self.poses.get(pose_name)
    }

    #[must_use]
    pub fn predict_pose(&self, pose_name: &str, lead_time_sec: f32) -> Option<XRPose> {
        self.poses
            .get(pose_name)
            .map(|p| p.predict_pose(lead_time_sec))
    }
}

// ============================================================================
// Part 2: Asymmetric Stereo Projection & VRS Gaze-Focus Foveation
// ============================================================================

/// Stereo eye selector.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum XrEye {
    Left = 0,
    Right = 1,
}

impl XrEye {
    /// Array index (`0` for Left, `1` for Right).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Lateral IPD multiplier (`-0.5` for Left, `+0.5` for Right).
    #[must_use]
    pub const fn half_ipd_sign(self) -> f32 {
        match self {
            Self::Left => -0.5,
            Self::Right => 0.5,
        }
    }
}

/// Depth NDC range convention for asymmetric projection matrices.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum DepthRange {
    /// Standard `[0.0, 1.0]` NDC depth (WebGPU / Vulkan Y-up).
    #[default]
    ZeroToOne,
    /// Reverse `[1.0, 0.0]` NDC depth (`1.0` at near, `0.0` at far).
    ReverseZeroToOne,
    /// Legacy OpenGL `[-1.0, 1.0]` NDC depth.
    MinusOneToOne,
}

/// Asymmetric field-of-view half-angles in radians (OpenXR `XrFovf` convention).
///
/// Mirrors OpenXR `XrFovf` (`angleLeft < 0`, `angleRight > 0`, `angleDown < 0`, `angleUp > 0`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XrFov {
    pub angle_left: f32,
    pub angle_right: f32,
    pub angle_up: f32,
    pub angle_down: f32,
}

impl Default for XrFov {
    fn default() -> Self {
        Self::symmetric(90.0_f32.to_radians(), 90.0_f32.to_radians())
    }
}

impl XrFov {
    #[must_use]
    pub const fn new(angle_left: f32, angle_right: f32, angle_up: f32, angle_down: f32) -> Self {
        Self {
            angle_left,
            angle_right,
            angle_up,
            angle_down,
        }
    }

    /// Builds a symmetric FOV from total horizontal and vertical FOV angles in radians.
    #[must_use]
    pub fn symmetric(horiz_fov_rad: f32, vert_fov_rad: f32) -> Self {
        let hx = horiz_fov_rad.abs() * 0.5;
        let hy = vert_fov_rad.abs() * 0.5;
        Self::new(-hx, hx, hy, -hy)
    }

    /// Realistic asymmetric HMD lens FOV where outer temporal angle exceeds nasal angle.
    #[must_use]
    pub fn asymmetric_hmd(eye: XrEye) -> Self {
        match eye {
            XrEye::Left => Self::new(-0.88, 0.72, 0.80, -0.85),
            XrEye::Right => Self::new(-0.72, 0.88, 0.80, -0.85),
        }
    }

    /// Tangent extents `[tan_left, tan_right, tan_up, tan_down]`.
    #[must_use]
    pub fn tangents(&self) -> [f32; 4] {
        [
            self.angle_left.tan(),
            self.angle_right.tan(),
            self.angle_up.tan(),
            self.angle_down.tan(),
        ]
    }

    /// Builds an off-axis asymmetric perspective projection matrix in column-major order.
    #[must_use]
    pub fn projection_matrix(&self, near: f32, far: f32, depth_range: DepthRange) -> [[f32; 4]; 4] {
        let n = near.max(1e-4);
        let f = far.max(n + 1e-3);
        let [tan_l, tan_r, tan_u, tan_d] = self.tangents();

        let tan_w = (tan_r - tan_l).max(1e-5);
        let tan_h = (tan_u - tan_d).max(1e-5);

        let sx = 2.0 / tan_w;
        let sy = 2.0 / tan_h;
        let ox = (tan_r + tan_l) / tan_w;
        let oy = (tan_u + tan_d) / tan_h;

        let (m22, m32) = match depth_range {
            DepthRange::ZeroToOne => (-f / (f - n), -(f * n) / (f - n)),
            DepthRange::ReverseZeroToOne => (n / (f - n), (f * n) / (f - n)),
            DepthRange::MinusOneToOne => (-(f + n) / (f - n), -(2.0 * f * n) / (f - n)),
        };

        [
            [sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [ox, oy, m22, -1.0],
            [0.0, 0.0, m32, 0.0],
        ]
    }
}

/// Complete view + projection matrices and world-space optical pose for one stereo eye.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct EyeViewProj {
    pub eye: XrEye,
    pub eye_world_pose: XrTransform,
    pub view_matrix: [[f32; 4]; 4],
    pub projection_matrix: [[f32; 4]; 4],
    pub view_projection_matrix: [[f32; 4]; 4],
}

impl EyeViewProj {
    /// Projects a world-space point into normalized device coordinates `[x, y, z]` (`None` if behind near camera plane).
    #[must_use]
    pub fn project_world_point(&self, world_pos: [f32; 3]) -> Option<[f32; 3]> {
        let clip = mat4_transform_point(self.view_projection_matrix, world_pos);
        if clip[3] <= 1e-6 || !clip.iter().all(|c| c.is_finite()) {
            return None;
        }
        Some([clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]])
    }
}

/// Computes asymmetric off-axis stereo view and projection matrices (`ZeroToOne` WGPU/Vulkan depth)
/// given a head world transform, eye selector, IPD in meters, `world_scale`, and asymmetric [`XrFov`].
///
/// Mirrors `XRInterface::get_camera_transform` + `get_projection_for_view` (`servers/xr/`).
#[must_use]
pub fn compute_eye_view_proj(
    head_world: &XrTransform,
    eye: XrEye,
    ipd_meters: f32,
    world_scale: f32,
    fov: XrFov,
    near: f32,
    far: f32,
) -> EyeViewProj {
    compute_eye_view_proj_with_options(
        head_world,
        eye,
        ipd_meters,
        world_scale,
        0.0,
        fov,
        near,
        far,
        DepthRange::ZeroToOne,
    )
}

/// Variant of [`compute_eye_view_proj`] supporting optical cant yaw and explicit [`DepthRange`].
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compute_eye_view_proj_with_options(
    head_world: &XrTransform,
    eye: XrEye,
    ipd_meters: f32,
    world_scale: f32,
    cant_yaw_rad: f32,
    fov: XrFov,
    near: f32,
    far: f32,
    depth_range: DepthRange,
) -> EyeViewProj {
    let ipd = if ipd_meters.is_finite() {
        ipd_meters.max(0.0)
    } else {
        0.063
    };
    let scale = if world_scale.is_finite() && world_scale > 0.0 {
        world_scale
    } else {
        1.0
    };
    let local_eye =
        XrTransform::from_position_yaw([eye.half_ipd_sign() * ipd * scale, 0.0, 0.0], cant_yaw_rad);
    let eye_world_pose = head_world.mul(&local_eye);
    let view_matrix = eye_world_pose.to_view_matrix();
    let projection_matrix = fov.projection_matrix(near * scale, far * scale, depth_range);
    let view_projection_matrix = mat4_mul(projection_matrix, view_matrix);
    EyeViewProj {
        eye,
        eye_world_pose,
        view_matrix,
        projection_matrix,
        view_projection_matrix,
    }
}

/// Foveated rendering intensity preset matching `XR_FB_foveation` / OpenXR foveation levels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum FoveationLevel {
    #[default]
    None,
    Low,
    Medium,
    High,
}

/// Variable-Rate Shading (VRS) tile coarseness (`VK_KHR_fragment_shading_rate`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum ShadingRate {
    #[default]
    Rate1x1,
    Rate1x2,
    Rate2x1,
    Rate2x2,
    Rate2x4,
    Rate4x2,
    Rate4x4,
}

impl ShadingRate {
    /// Pixel footprint `(width, height)` per shaded invocation.
    #[must_use]
    pub const fn block_size(self) -> (u8, u8) {
        match self {
            Self::Rate1x1 => (1, 1),
            Self::Rate1x2 => (1, 2),
            Self::Rate2x1 => (2, 1),
            Self::Rate2x2 => (2, 2),
            Self::Rate2x4 => (2, 4),
            Self::Rate4x2 => (4, 2),
            Self::Rate4x4 => (4, 4),
        }
    }

    /// Relative fragment shading cost compared to `Rate1x1`.
    #[must_use]
    pub fn relative_cost(self) -> f32 {
        let (w, h) = self.block_size();
        1.0 / f32::from(w * h)
    }
}

/// Maximum VRS foveation tile count along a single eye axis.
pub const MAX_VRS_TILES_PER_AXIS: u32 = 1024;

/// Maximum total VRS foveation tiles allocated per eye (`512x512 = 262_144` tiles) preventing
/// release overflow and OOM DoS on adversarial tile dimensions.
pub const MAX_VRS_TILES: usize = 262_144;

/// Variable-rate shading foveation gaze-focus mask output for an eye render target.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct FoveationMask {
    pub tiles_x: u32,
    pub tiles_y: u32,
    pub focal_uv: [f32; 2],
    pub rates: Vec<ShadingRate>,
}

impl FoveationMask {
    /// Returns the VRS [`ShadingRate`] at tile `(tx, ty)`.
    #[must_use]
    pub fn rate_at(&self, tx: u32, ty: u32) -> Option<ShadingRate> {
        if tx >= self.tiles_x || ty >= self.tiles_y {
            return None;
        }
        let idx = (ty as usize)
            .checked_mul(self.tiles_x as usize)
            .and_then(|row| row.checked_add(tx as usize))?;
        self.rates.get(idx).copied()
    }

    /// Number of full-resolution `1x1` foveal tiles.
    #[must_use]
    pub fn full_res_tile_count(&self) -> usize {
        self.rates
            .iter()
            .filter(|&&r| r == ShadingRate::Rate1x1)
            .count()
    }

    /// Estimated average shading workload fraction in `(0.0, 1.0]` (`1.0` = no savings).
    #[must_use]
    pub fn estimated_shading_ratio(&self) -> f32 {
        if self.rates.is_empty() {
            return 1.0;
        }
        let sum: f32 = self.rates.iter().map(|r| r.relative_cost()).sum();
        sum / (self.rates.len() as f32)
    }
}

/// Fixed/dynamic eye-tracked VRS foveation configuration.
///
/// Mirrors `OpenXRInterface::foveation_level` & `XR_FB_foveation_configuration` (`modules/openxr/`).
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct FoveationProfile {
    pub level: FoveationLevel,
    pub dynamic: bool,
    pub vertical_offset: f32,
    pub gaze_uv: [f32; 2],
    /// Elliptical aspect multiplier `(x, y)` matching asymmetric horizontal/vertical falloff.
    pub aspect_gain: [f32; 2],
}

impl Default for FoveationProfile {
    fn default() -> Self {
        Self {
            level: FoveationLevel::None,
            dynamic: true,
            vertical_offset: 0.0,
            gaze_uv: [0.5, 0.5],
            aspect_gain: [1.0, 1.0],
        }
    }
}

impl FoveationProfile {
    #[must_use]
    pub fn new(level: FoveationLevel, dynamic: bool) -> Self {
        Self {
            level,
            dynamic,
            ..Self::default()
        }
    }

    /// Maps an eye-tracked gaze direction vector in view space (`-Z` forward) onto normalized
    /// texture UV `[0..1, 0..1]` inside the given asymmetric [`XrFov`].
    #[must_use]
    pub fn gaze_ray_to_uv(fov: &XrFov, view_space_dir: [f32; 3]) -> Option<[f32; 2]> {
        if !view_space_dir.iter().all(|c| c.is_finite()) || view_space_dir[2] >= -1e-5 {
            return None;
        }
        let d = -view_space_dir[2];
        let tx = view_space_dir[0] / d;
        let ty = view_space_dir[1] / d;
        let [tan_l, tan_r, tan_u, tan_d] = fov.tangents();
        let w = (tan_r - tan_l).max(1e-5);
        let h = (tan_u - tan_d).max(1e-5);
        let u = ((tx - tan_l) / w).clamp(0.0, 1.0);
        let v = ((ty - tan_d) / h).clamp(0.0, 1.0);
        Some([u, v])
    }

    /// Computes normalized inner (`1x1`) and middle (`2x2`) ring radii based on [`FoveationLevel`].
    #[must_use]
    pub fn ring_radii(&self) -> (f32, f32) {
        match self.level {
            FoveationLevel::None => (f32::INFINITY, f32::INFINITY),
            FoveationLevel::Low => (0.38, 0.62),
            FoveationLevel::Medium => (0.28, 0.48),
            FoveationLevel::High => (0.18, 0.34),
        }
    }

    /// Generates the per-tile variable-rate shading mask centered on `gaze_uv_override`
    /// (or `self.gaze_uv` adjusted by `vertical_offset`).
    ///
    /// Dimensions are safely clamped to `1..=MAX_VRS_TILES_PER_AXIS` and total tiles to
    /// `MAX_VRS_TILES` using checked arithmetic so `rates.len() == tiles_x * tiles_y` always holds.
    #[must_use]
    pub fn generate_vrs_mask(
        &self,
        tiles_x: u32,
        tiles_y: u32,
        gaze_uv_override: Option<[f32; 2]>,
    ) -> FoveationMask {
        let tx_count = tiles_x.clamp(1, MAX_VRS_TILES_PER_AXIS);
        let max_ty = (MAX_VRS_TILES / (tx_count as usize))
            .clamp(1, MAX_VRS_TILES_PER_AXIS as usize) as u32;
        let ty_count = tiles_y.clamp(1, max_ty);
        let base_uv = gaze_uv_override.unwrap_or(self.gaze_uv);
        let base_u = if base_uv[0].is_finite() {
            base_uv[0]
        } else {
            0.5
        };
        let base_v = if base_uv[1].is_finite() {
            base_uv[1]
        } else {
            0.5
        };
        let v_off = if self.vertical_offset.is_finite() {
            self.vertical_offset
        } else {
            0.0
        };
        let focal_uv = [
            base_u.clamp(0.05, 0.95),
            (base_v + v_off * 0.25).clamp(0.05, 0.95),
        ];

        let (r_inner, r_mid) = self.ring_radii();
        let gx = if self.aspect_gain[0].is_finite() {
            self.aspect_gain[0].max(0.25)
        } else {
            1.0
        };
        let gy = if self.aspect_gain[1].is_finite() {
            self.aspect_gain[1].max(0.25)
        } else {
            1.0
        };

        let total_tiles = (tx_count as usize).checked_mul(ty_count as usize).unwrap_or(1);
        let mut rates = Vec::with_capacity(total_tiles);
        for ty in 0..ty_count {
            let v = (ty as f32 + 0.5) / (ty_count as f32);
            let dy = (v - focal_uv[1]) * gy;
            for tx in 0..tx_count {
                let u = (tx as f32 + 0.5) / (tx_count as f32);
                let dx = (u - focal_uv[0]) * gx;
                let dist = (dx * dx + dy * dy).sqrt();
                let rate = if self.level == FoveationLevel::None || dist <= r_inner {
                    ShadingRate::Rate1x1
                } else if dist <= r_mid {
                    // Anisotropic periphery ring preserves edge orientation before dropping to 2x2
                    if dx.abs() > dy.abs() * 1.4 {
                        ShadingRate::Rate2x1
                    } else if dy.abs() > dx.abs() * 1.4 {
                        ShadingRate::Rate1x2
                    } else {
                        ShadingRate::Rate2x2
                    }
                } else if dist <= r_mid * 1.35 {
                    if dx.abs() > dy.abs() * 1.25 {
                        ShadingRate::Rate4x2
                    } else {
                        ShadingRate::Rate2x4
                    }
                } else {
                    ShadingRate::Rate4x4
                };
                rates.push(rate);
            }
        }

        FoveationMask {
            tiles_x: tx_count,
            tiles_y: ty_count,
            focal_uv,
            rates,
        }
    }
}

// ============================================================================
// Part 3: 26-Joint OpenXR Hand Tracking Skeleton (XRHandTracker)
// ============================================================================

/// Finger chain selector in a 26-joint OpenXR hand skeleton.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum XrFinger {
    Thumb = 0,
    Index = 1,
    Middle = 2,
    Ring = 3,
    Little = 4,
}

impl XrFinger {
    pub const ALL: [Self; 5] = [
        Self::Thumb,
        Self::Index,
        Self::Middle,
        Self::Ring,
        Self::Little,
    ];

    /// Ordered joint chain from metacarpal to fingertip for this finger.
    #[must_use]
    pub const fn joint_chain(self) -> &'static [XrHandJoint] {
        match self {
            Self::Thumb => &[
                XrHandJoint::ThumbMetacarpal,
                XrHandJoint::ThumbProximal,
                XrHandJoint::ThumbDistal,
                XrHandJoint::ThumbTip,
            ],
            Self::Index => &[
                XrHandJoint::IndexMetacarpal,
                XrHandJoint::IndexProximal,
                XrHandJoint::IndexIntermediate,
                XrHandJoint::IndexDistal,
                XrHandJoint::IndexTip,
            ],
            Self::Middle => &[
                XrHandJoint::MiddleMetacarpal,
                XrHandJoint::MiddleProximal,
                XrHandJoint::MiddleIntermediate,
                XrHandJoint::MiddleDistal,
                XrHandJoint::MiddleTip,
            ],
            Self::Ring => &[
                XrHandJoint::RingMetacarpal,
                XrHandJoint::RingProximal,
                XrHandJoint::RingIntermediate,
                XrHandJoint::RingDistal,
                XrHandJoint::RingTip,
            ],
            Self::Little => &[
                XrHandJoint::LittleMetacarpal,
                XrHandJoint::LittleProximal,
                XrHandJoint::LittleIntermediate,
                XrHandJoint::LittleDistal,
                XrHandJoint::LittleTip,
            ],
        }
    }

    #[must_use]
    pub const fn tip_joint(self) -> XrHandJoint {
        match self {
            Self::Thumb => XrHandJoint::ThumbTip,
            Self::Index => XrHandJoint::IndexTip,
            Self::Middle => XrHandJoint::MiddleTip,
            Self::Ring => XrHandJoint::RingTip,
            Self::Little => XrHandJoint::LittleTip,
        }
    }
}

/// Exact 26-joint OpenXR `XrHandJointEXT` layout (`0..=25`).
///
/// Mirrors `XRHandTracker::HandJoint` (`servers/xr/xr_hand_tracker.h`).
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum XrHandJoint {
    Palm = 0,
    Wrist = 1,
    ThumbMetacarpal = 2,
    ThumbProximal = 3,
    ThumbDistal = 4,
    ThumbTip = 5,
    IndexMetacarpal = 6,
    IndexProximal = 7,
    IndexIntermediate = 8,
    IndexDistal = 9,
    IndexTip = 10,
    MiddleMetacarpal = 11,
    MiddleProximal = 12,
    MiddleIntermediate = 13,
    MiddleDistal = 14,
    MiddleTip = 15,
    RingMetacarpal = 16,
    RingProximal = 17,
    RingIntermediate = 18,
    RingDistal = 19,
    RingTip = 20,
    LittleMetacarpal = 21,
    LittleProximal = 22,
    LittleIntermediate = 23,
    LittleDistal = 24,
    LittleTip = 25,
}

impl XrHandJoint {
    pub const ALL: [Self; XR_HAND_JOINT_COUNT] = [
        Self::Palm,
        Self::Wrist,
        Self::ThumbMetacarpal,
        Self::ThumbProximal,
        Self::ThumbDistal,
        Self::ThumbTip,
        Self::IndexMetacarpal,
        Self::IndexProximal,
        Self::IndexIntermediate,
        Self::IndexDistal,
        Self::IndexTip,
        Self::MiddleMetacarpal,
        Self::MiddleProximal,
        Self::MiddleIntermediate,
        Self::MiddleDistal,
        Self::MiddleTip,
        Self::RingMetacarpal,
        Self::RingProximal,
        Self::RingIntermediate,
        Self::RingDistal,
        Self::RingTip,
        Self::LittleMetacarpal,
        Self::LittleProximal,
        Self::LittleIntermediate,
        Self::LittleDistal,
        Self::LittleTip,
    ];

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < XR_HAND_JOINT_COUNT {
            Some(Self::ALL[idx])
        } else {
            None
        }
    }

    /// Parent joint index in the OpenXR skeleton hierarchy (`Wrist` -> `None`, `Palm` -> `Wrist`).
    #[must_use]
    pub const fn parent(self) -> Option<Self> {
        match self {
            Self::Wrist => None,
            Self::Palm
            | Self::ThumbMetacarpal
            | Self::IndexMetacarpal
            | Self::MiddleMetacarpal
            | Self::RingMetacarpal
            | Self::LittleMetacarpal => Some(Self::Wrist),
            Self::ThumbProximal => Some(Self::ThumbMetacarpal),
            Self::ThumbDistal => Some(Self::ThumbProximal),
            Self::ThumbTip => Some(Self::ThumbDistal),
            Self::IndexProximal => Some(Self::IndexMetacarpal),
            Self::IndexIntermediate => Some(Self::IndexProximal),
            Self::IndexDistal => Some(Self::IndexIntermediate),
            Self::IndexTip => Some(Self::IndexDistal),
            Self::MiddleProximal => Some(Self::MiddleMetacarpal),
            Self::MiddleIntermediate => Some(Self::MiddleProximal),
            Self::MiddleDistal => Some(Self::MiddleIntermediate),
            Self::MiddleTip => Some(Self::MiddleDistal),
            Self::RingProximal => Some(Self::RingMetacarpal),
            Self::RingIntermediate => Some(Self::RingProximal),
            Self::RingDistal => Some(Self::RingIntermediate),
            Self::RingTip => Some(Self::RingDistal),
            Self::LittleProximal => Some(Self::LittleMetacarpal),
            Self::LittleIntermediate => Some(Self::LittleProximal),
            Self::LittleDistal => Some(Self::LittleIntermediate),
            Self::LittleTip => Some(Self::LittleDistal),
        }
    }

    #[must_use]
    pub const fn finger(self) -> Option<XrFinger> {
        match self {
            Self::ThumbMetacarpal | Self::ThumbProximal | Self::ThumbDistal | Self::ThumbTip => {
                Some(XrFinger::Thumb)
            }
            Self::IndexMetacarpal
            | Self::IndexProximal
            | Self::IndexIntermediate
            | Self::IndexDistal
            | Self::IndexTip => Some(XrFinger::Index),
            Self::MiddleMetacarpal
            | Self::MiddleProximal
            | Self::MiddleIntermediate
            | Self::MiddleDistal
            | Self::MiddleTip => Some(XrFinger::Middle),
            Self::RingMetacarpal
            | Self::RingProximal
            | Self::RingIntermediate
            | Self::RingDistal
            | Self::RingTip => Some(XrFinger::Ring),
            Self::LittleMetacarpal
            | Self::LittleProximal
            | Self::LittleIntermediate
            | Self::LittleDistal
            | Self::LittleTip => Some(XrFinger::Little),
            Self::Palm | Self::Wrist => None,
        }
    }
}

/// Source reporting hand skeleton data.
///
/// Mirrors `XRHandTracker::HandTrackingSource` (`servers/xr/xr_hand_tracker.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub enum XrHandTrackingSource {
    #[default]
    Unknown,
    Unobstructed,
    Controller,
    NotTracked,
}

/// Per-joint state inside [`XRHandTracker`].
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub struct XrHandJointData {
    pub transform: XrTransform,
    pub linear_velocity: [f32; 3],
    pub angular_velocity: [f32; 3],
    pub radius: f32,
    pub is_valid: bool,
    pub is_tracked: bool,
}

impl Default for XrHandJointData {
    fn default() -> Self {
        Self {
            transform: XrTransform::IDENTITY,
            linear_velocity: [0.0, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.0],
            radius: 0.008,
            is_valid: false,
            is_tracked: false,
        }
    }
}

/// 26-joint OpenXR articulated hand skeleton tracker with pinch/grip/curl metrics.
///
/// Mirrors `XRHandTracker` (`servers/xr/xr_hand_tracker.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XRHandTracker {
    pub hand: XrHandSide,
    pub source: XrHandTrackingSource,
    pub has_tracking_data: bool,
    pub joints: [XrHandJointData; XR_HAND_JOINT_COUNT],
}

/// Idiomatic alias matching OpenXR naming alongside [`XRHandTracker`].
pub type XrHandTracker = XRHandTracker;

impl XRHandTracker {
    #[must_use]
    pub fn new(hand: XrHandSide) -> Self {
        Self {
            hand,
            source: XrHandTrackingSource::Unknown,
            has_tracking_data: false,
            joints: [XrHandJointData::default(); XR_HAND_JOINT_COUNT],
        }
    }

    #[must_use]
    pub const fn joint(&self, joint: XrHandJoint) -> &XrHandJointData {
        &self.joints[joint.index()]
    }

    pub fn set_joint(&mut self, joint: XrHandJoint, data: XrHandJointData) {
        self.joints[joint.index()] = data;
    }

    /// Computes normalized finger curl in `[0.0, 1.0]` (`0.0` = straight open, `1.0` = tightly curled)
    /// from cumulative inter-segment bending angles along the finger's bone chain.
    #[must_use]
    pub fn finger_curl(&self, finger: XrFinger) -> f32 {
        let chain = finger.joint_chain();
        if chain.len() < 3 {
            return 0.0;
        }
        let mut bend_sum_rad = 0.0_f32;
        let mut seg_count = 0.0_f32;

        for win in chain.windows(3) {
            let j0 = &self.joints[win[0].index()];
            let j1 = &self.joints[win[1].index()];
            let j2 = &self.joints[win[2].index()];
            if !j0.is_valid || !j1.is_valid || !j2.is_valid {
                continue;
            }
            let d0 = vec3_normalize(vec3_sub(j1.transform.position, j0.transform.position));
            let d1 = vec3_normalize(vec3_sub(j2.transform.position, j1.transform.position));
            if vec3_len(d0) <= 1e-5 || vec3_len(d1) <= 1e-5 {
                continue;
            }
            let cos_theta = vec3_dot(d0, d1).clamp(-1.0, 1.0);
            bend_sum_rad += cos_theta.acos();
            seg_count += 1.0;
        }

        if seg_count <= 0.0 {
            return 0.0;
        }
        // ~150 degrees total flexion across 2..3 joints corresponds to a tight curl (~2.6 rad).
        let max_curl_rad = if finger == XrFinger::Thumb {
            1.65
        } else {
            2.65
        };
        (bend_sum_rad / max_curl_rad).clamp(0.0, 1.0)
    }

    /// Computes normalized thumb-to-finger pinch strength in `[0.0, 1.0]` (`1.0` = touching).
    #[must_use]
    pub fn pinch_strength(&self, target_finger: XrFinger) -> f32 {
        if target_finger == XrFinger::Thumb {
            return 0.0;
        }
        let thumb_tip = self.joint(XrHandJoint::ThumbTip);
        let finger_tip = self.joint(target_finger.tip_joint());
        if !thumb_tip.is_valid || !finger_tip.is_valid {
            return 0.0;
        }
        let dist = vec3_len(vec3_sub(
            thumb_tip.transform.position,
            finger_tip.transform.position,
        ));
        let contact_gap = (thumb_tip.radius + finger_tip.radius).max(0.008);
        let open_gap = contact_gap + 0.055;
        (1.0 - (dist - contact_gap) / (open_gap - contact_gap)).clamp(0.0, 1.0)
    }

    /// Composite grip/fist strength in `[0.0, 1.0]` from non-thumb finger curls.
    #[must_use]
    pub fn grip_strength(&self) -> f32 {
        let curls = [
            self.finger_curl(XrFinger::Index),
            self.finger_curl(XrFinger::Middle),
            self.finger_curl(XrFinger::Ring),
            self.finger_curl(XrFinger::Little),
        ];
        (curls.iter().sum::<f32>() / 4.0).clamp(0.0, 1.0)
    }

    /// Fraction of the 26 joints that have active tracked poses in `[0.0, 1.0]`.
    #[must_use]
    pub fn tracking_confidence(&self) -> f32 {
        if !self.has_tracking_data {
            return 0.0;
        }
        let score: f32 = self
            .joints
            .iter()
            .map(|j| {
                if j.is_valid && j.is_tracked {
                    1.0
                } else if j.is_valid {
                    0.5
                } else {
                    0.0
                }
            })
            .sum();
        (score / (XR_HAND_JOINT_COUNT as f32)).clamp(0.0, 1.0)
    }

    /// Synthesizes an anatomically consistent 26-joint skeleton for headless simulation and tests.
    ///
    /// `finger_curls` orders `[Thumb, Index, Middle, Ring, Little]` in `0.0..=1.0`.
    #[must_use]
    pub fn synthetic_pose(
        hand: XrHandSide,
        wrist_pos: [f32; 3],
        finger_curls: [f32; 5],
        thumb_index_pinch: bool,
    ) -> Self {
        let mut tracker = Self::new(hand);
        tracker.source = XrHandTrackingSource::Unobstructed;
        tracker.has_tracking_data = true;

        let side_sign = match hand {
            XrHandSide::Left => 1.0_f32,
            XrHandSide::Right => -1.0_f32,
        };

        tracker.set_joint(
            XrHandJoint::Wrist,
            XrHandJointData {
                transform: XrTransform::new(wrist_pos, [0.0, 0.0, 0.0, 1.0]),
                radius: 0.025,
                is_valid: true,
                is_tracked: true,
                ..XrHandJointData::default()
            },
        );
        tracker.set_joint(
            XrHandJoint::Palm,
            XrHandJointData {
                transform: XrTransform::new(
                    vec3_add(wrist_pos, [0.0, 0.0, -0.055]),
                    [0.0, 0.0, 0.0, 1.0],
                ),
                radius: 0.024,
                is_valid: true,
                is_tracked: true,
                ..XrHandJointData::default()
            },
        );

        let lateral_offsets = [0.032, 0.022, 0.004, -0.014, -0.030];
        let seg_lengths: [&[f32]; 5] = [
            &[0.035, 0.030, 0.024],        // Thumb: meta->prox->dist->tip
            &[0.055, 0.038, 0.024, 0.018], // Index: meta->prox->inter->dist->tip
            &[0.058, 0.042, 0.026, 0.019], // Middle
            &[0.054, 0.039, 0.024, 0.018], // Ring
            &[0.048, 0.031, 0.019, 0.015], // Little
        ];

        for (fi, &finger) in XrFinger::ALL.iter().enumerate() {
            let chain = finger.joint_chain();
            let curl = finger_curls[fi].clamp(0.0, 1.0);
            let mut pos = vec3_add(wrist_pos, [lateral_offsets[fi] * side_sign, 0.0, -0.02]);
            let mut pitch_acc = 0.0_f32;
            let per_joint_bend = if finger == XrFinger::Thumb {
                curl * 0.80
            } else {
                curl * 0.90
            };

            let base_yaw = if finger == XrFinger::Thumb {
                -0.65 * side_sign
            } else {
                0.0
            };
            let q_base = quat_from_axis_angle([0.0, 1.0, 0.0], base_yaw);

            tracker.set_joint(
                chain[0],
                XrHandJointData {
                    transform: XrTransform::new(pos, q_base),
                    radius: 0.010,
                    is_valid: true,
                    is_tracked: true,
                    ..XrHandJointData::default()
                },
            );

            for (seg_idx, &joint) in chain[1..].iter().enumerate() {
                if seg_idx > 0 {
                    pitch_acc -= per_joint_bend;
                }
                let q = quat_normalize(quat_mul(
                    q_base,
                    quat_from_axis_angle([1.0, 0.0, 0.0], pitch_acc),
                ));
                let len = seg_lengths[fi][seg_idx];
                let step = quat_rotate_vec3(q, [0.0, 0.0, -len]);
                pos = vec3_add(pos, step);
                tracker.set_joint(
                    joint,
                    XrHandJointData {
                        transform: XrTransform::new(pos, q),
                        radius: if seg_idx + 1 == chain.len() - 1 {
                            0.007
                        } else {
                            0.009
                        },
                        is_valid: true,
                        is_tracked: true,
                        ..XrHandJointData::default()
                    },
                );
            }
        }

        if thumb_index_pinch {
            let index_pos = tracker.joint(XrHandJoint::IndexTip).transform.position;
            let thumb_pos = vec3_add(index_pos, [0.0, -0.004, 0.002]);
            tracker.joints[XrHandJoint::ThumbTip.index()]
                .transform
                .position = thumb_pos;
        }

        tracker
    }
}

// ============================================================================
// Part 4: OpenXR Action Sets, Interaction Profiles, InputMap Bridge & Haptics
// ============================================================================

/// OpenXR action value kind.
///
/// Mirrors `OpenXRAction::ActionType` (`modules/openxr/action_map/openxr_action.h`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum XrActionType {
    Bool,
    Float,
    Vector2,
    Pose,
    Haptic,
}

/// Live typed sample value for an OpenXR action.
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub enum XrActionValue {
    Bool(bool),
    Float(f32),
    Vector2([f32; 2]),
    Pose(XRPose),
}

/// Declaration of a single action inside an [`XrActionSet`].
///
/// Mirrors `OpenXRAction` (`modules/openxr/action_map/openxr_action.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XrActionSpec {
    pub name: String,
    pub localized_name: String,
    pub action_type: XrActionType,
    pub toplevel_paths: Vec<String>,
    pub deadzone: f32,
}

impl XrActionSpec {
    #[must_use]
    pub fn new(name: impl Into<String>, action_type: XrActionType) -> Self {
        let name_str = name.into();
        Self {
            localized_name: name_str.clone(),
            name: name_str,
            action_type,
            toplevel_paths: vec![
                "/user/hand/left".to_string(),
                "/user/hand/right".to_string(),
            ],
            deadzone: 0.15,
        }
    }

    #[must_use]
    pub fn with_deadzone(mut self, deadzone: f32) -> Self {
        self.deadzone = deadzone.clamp(0.0, 1.0);
        self
    }

    #[must_use]
    pub fn with_toplevel_paths(mut self, paths: Vec<String>) -> Self {
        self.toplevel_paths = paths;
        self
    }
}

/// Named group of OpenXR actions with priority and active toggle.
///
/// Mirrors `OpenXRActionSet` (`modules/openxr/action_map/openxr_action_set.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XrActionSet {
    pub name: String,
    pub localized_name: String,
    pub priority: u32,
    pub enabled: bool,
    pub actions: BTreeMap<String, XrActionSpec>,
}

impl XrActionSet {
    #[must_use]
    pub fn new(name: impl Into<String>, priority: u32) -> Self {
        let name_str = name.into();
        Self {
            localized_name: name_str.clone(),
            name: name_str,
            priority,
            enabled: true,
            actions: BTreeMap::new(),
        }
    }

    pub fn add_action(&mut self, spec: XrActionSpec) {
        self.actions.insert(spec.name.clone(), spec);
    }

    #[must_use]
    pub fn get_action(&self, name: &str) -> Option<&XrActionSpec> {
        self.actions.get(name)
    }
}

/// Mapping from a physical OpenXR component path to an abstract action and [`InputTrigger`].
///
/// Mirrors `OpenXRIPBinding` (`modules/openxr/action_map/openxr_interaction_profile.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XrBindingEntry {
    pub action_set: String,
    pub action_name: String,
    pub openxr_path: String,
    pub hand: Option<XrHandSide>,
    pub input_triggers: Vec<InputTrigger>,
    /// Optional 4-directional action names `[neg_x, pos_x, neg_y, pos_y]` for `Vector2` sticks.
    pub vector_axis_actions: Option<[String; 4]>,
}

/// Canonical OpenXR component path to `foreplay-platform::input_map` [`InputTrigger`] mapper.
#[must_use]
pub fn map_openxr_path_to_triggers(
    openxr_path: &str,
    pad_left: u32,
    pad_right: u32,
) -> (Option<XrHandSide>, Vec<InputTrigger>) {
    let (hand, pad) = if openxr_path.starts_with("/user/hand/left") {
        (Some(XrHandSide::Left), Some(pad_left))
    } else if openxr_path.starts_with("/user/hand/right") {
        (Some(XrHandSide::Right), Some(pad_right))
    } else {
        (None, None)
    };

    let triggers = if openxr_path.ends_with("/input/trigger/value")
        || openxr_path.ends_with("/input/trigger/click")
    {
        let btn = match hand {
            Some(XrHandSide::Right) => GamepadButtonId::RightTrigger2,
            _ => GamepadButtonId::LeftTrigger2,
        };
        vec![InputTrigger::gamepad_button(pad, btn)]
    } else if openxr_path.ends_with("/input/squeeze/value")
        || openxr_path.ends_with("/input/squeeze/click")
        || openxr_path.ends_with("/input/grip/click")
    {
        let btn = match hand {
            Some(XrHandSide::Right) => GamepadButtonId::RightTrigger,
            _ => GamepadButtonId::LeftTrigger,
        };
        vec![InputTrigger::gamepad_button(pad, btn)]
    } else if openxr_path.ends_with("/input/a/click") || openxr_path.ends_with("/input/x/click") {
        vec![InputTrigger::gamepad_button(pad, GamepadButtonId::South)]
    } else if openxr_path.ends_with("/input/b/click") || openxr_path.ends_with("/input/y/click") {
        vec![InputTrigger::gamepad_button(pad, GamepadButtonId::East)]
    } else if openxr_path.ends_with("/input/menu/click")
        || openxr_path.ends_with("/input/system/click")
    {
        vec![InputTrigger::gamepad_button(pad, GamepadButtonId::Start)]
    } else if openxr_path.ends_with("/input/thumbstick/click")
        || openxr_path.ends_with("/input/trackpad/click")
    {
        let btn = match hand {
            Some(XrHandSide::Right) => GamepadButtonId::RightThumb,
            _ => GamepadButtonId::LeftThumb,
        };
        vec![InputTrigger::gamepad_button(pad, btn)]
    } else if openxr_path.ends_with("/input/select/click") {
        vec![InputTrigger::gamepad_button(pad, GamepadButtonId::Select)]
    } else if openxr_path.ends_with("/input/thumbstick/x")
        || openxr_path.ends_with("/input/trackpad/x")
    {
        let axis = match hand {
            Some(XrHandSide::Right) => GamepadAxisId::RightStickX,
            _ => GamepadAxisId::LeftStickX,
        };
        vec![
            InputTrigger::gamepad_axis(pad, axis, 1.0),
            InputTrigger::gamepad_axis(pad, axis, -1.0),
        ]
    } else if openxr_path.ends_with("/input/thumbstick/y")
        || openxr_path.ends_with("/input/trackpad/y")
    {
        let axis = match hand {
            Some(XrHandSide::Right) => GamepadAxisId::RightStickY,
            _ => GamepadAxisId::LeftStickY,
        };
        vec![
            InputTrigger::gamepad_axis(pad, axis, 1.0),
            InputTrigger::gamepad_axis(pad, axis, -1.0),
        ]
    } else if openxr_path.ends_with("/input/thumbstick") || openxr_path.ends_with("/input/trackpad")
    {
        let (ax, ay) = match hand {
            Some(XrHandSide::Right) => (GamepadAxisId::RightStickX, GamepadAxisId::RightStickY),
            _ => (GamepadAxisId::LeftStickX, GamepadAxisId::LeftStickY),
        };
        vec![
            InputTrigger::gamepad_axis(pad, ax, 1.0),
            InputTrigger::gamepad_axis(pad, ax, -1.0),
            InputTrigger::gamepad_axis(pad, ay, 1.0),
            InputTrigger::gamepad_axis(pad, ay, -1.0),
        ]
    } else {
        Vec::new()
    };

    (hand, triggers)
}

/// OpenXR Interaction Profile binding table mapping controller paths to actions & [`InputMap`].
///
/// Mirrors `OpenXRInteractionProfile` (`modules/openxr/action_map/openxr_interaction_profile.h`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XrInteractionProfile {
    pub profile_path: String,
    pub bindings: Vec<XrBindingEntry>,
}

impl XrInteractionProfile {
    #[must_use]
    pub fn new(profile_path: impl Into<String>) -> Self {
        Self {
            profile_path: profile_path.into(),
            bindings: Vec::new(),
        }
    }

    /// Binds an OpenXR component path (e.g. `"/user/hand/left/input/trigger/value"`) to an action.
    pub fn bind_path(
        &mut self,
        action_set: impl Into<String>,
        action_name: impl Into<String>,
        openxr_path: impl Into<String>,
    ) {
        let path = openxr_path.into();
        let (hand, input_triggers) = map_openxr_path_to_triggers(&path, XR_PAD_LEFT, XR_PAD_RIGHT);
        self.bindings.push(XrBindingEntry {
            action_set: action_set.into(),
            action_name: action_name.into(),
            openxr_path: path,
            hand,
            input_triggers,
            vector_axis_actions: None,
        });
    }

    /// Binds a 2D thumbstick/trackpad path to both an action name and 4 directional `InputMap` actions
    /// (`[neg_x, pos_x, neg_y, pos_y]`) compatible with [`InputServer::get_vector`].
    pub fn bind_vector2_path(
        &mut self,
        action_set: impl Into<String>,
        action_name: impl Into<String>,
        openxr_path: impl Into<String>,
        axis_actions: [String; 4],
    ) {
        let path = openxr_path.into();
        let (hand, input_triggers) = map_openxr_path_to_triggers(&path, XR_PAD_LEFT, XR_PAD_RIGHT);
        self.bindings.push(XrBindingEntry {
            action_set: action_set.into(),
            action_name: action_name.into(),
            openxr_path: path,
            hand,
            input_triggers,
            vector_axis_actions: Some(axis_actions),
        });
    }

    /// Preset interaction profile for `/interaction_profiles/oculus/touch_controller`.
    #[must_use]
    pub fn oculus_touch_default() -> Self {
        let mut p = Self::new("/interaction_profiles/oculus/touch_controller");
        p.bind_path("gameplay", "trigger", "/user/hand/left/input/trigger/value");
        p.bind_path(
            "gameplay",
            "trigger",
            "/user/hand/right/input/trigger/value",
        );
        p.bind_path("gameplay", "grip", "/user/hand/left/input/squeeze/value");
        p.bind_path("gameplay", "grip", "/user/hand/right/input/squeeze/value");
        p.bind_path(
            "gameplay",
            "primary_click",
            "/user/hand/right/input/a/click",
        );
        p.bind_path(
            "gameplay",
            "secondary_click",
            "/user/hand/right/input/b/click",
        );
        p.bind_path("gameplay", "x_click", "/user/hand/left/input/x/click");
        p.bind_path("gameplay", "y_click", "/user/hand/left/input/y/click");
        p.bind_path("gameplay", "menu", "/user/hand/left/input/menu/click");
        p.bind_vector2_path(
            "gameplay",
            "move",
            "/user/hand/left/input/thumbstick",
            [
                "move_left".to_string(),
                "move_right".to_string(),
                "move_down".to_string(),
                "move_up".to_string(),
            ],
        );
        p.bind_vector2_path(
            "gameplay",
            "look",
            "/user/hand/right/input/thumbstick",
            [
                "look_left".to_string(),
                "look_right".to_string(),
                "look_down".to_string(),
                "look_up".to_string(),
            ],
        );
        p
    }

    /// Preset interaction profile for `/interaction_profiles/valve/index_controller`.
    #[must_use]
    pub fn valve_index_default() -> Self {
        let mut p = Self::new("/interaction_profiles/valve/index_controller");
        p.bind_path("gameplay", "trigger", "/user/hand/left/input/trigger/value");
        p.bind_path(
            "gameplay",
            "trigger",
            "/user/hand/right/input/trigger/value",
        );
        p.bind_path("gameplay", "grip", "/user/hand/left/input/squeeze/value");
        p.bind_path("gameplay", "grip", "/user/hand/right/input/squeeze/value");
        p.bind_path(
            "gameplay",
            "primary_click",
            "/user/hand/right/input/a/click",
        );
        p.bind_path(
            "gameplay",
            "secondary_click",
            "/user/hand/right/input/b/click",
        );
        p.bind_vector2_path(
            "gameplay",
            "move",
            "/user/hand/left/input/thumbstick",
            [
                "move_left".to_string(),
                "move_right".to_string(),
                "move_down".to_string(),
                "move_up".to_string(),
            ],
        );
        p
    }

    /// Preset interaction profile for `/interaction_profiles/khr/simple_controller`.
    #[must_use]
    pub fn simple_controller_default() -> Self {
        let mut p = Self::new("/interaction_profiles/khr/simple_controller");
        p.bind_path("gameplay", "select", "/user/hand/left/input/select/click");
        p.bind_path("gameplay", "select", "/user/hand/right/input/select/click");
        p.bind_path("gameplay", "menu", "/user/hand/left/input/menu/click");
        p.bind_path("gameplay", "menu", "/user/hand/right/input/menu/click");
        p
    }
}

/// Queued XR haptic vibration pulse (`Mirrors XRInterface::trigger_haptic_pulse`).
#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
pub struct XrHapticPulse {
    pub hand: XrHandSide,
    pub action_name: String,
    /// Carrier frequency in Hz (`0.0` = runtime unspecified default).
    pub frequency_hz: f32,
    /// Normalized intensity in `0.0..=1.0`.
    pub amplitude: f32,
    /// Total requested duration in seconds.
    pub duration_sec: f32,
    /// Remaining duration in seconds as ticked by [`XRServer::tick_haptics`].
    pub remaining_sec: f32,
}

impl XrHapticPulse {
    pub fn new(
        hand: XrHandSide,
        action_name: impl Into<String>,
        frequency_hz: f32,
        amplitude: f32,
        duration_sec: f32,
    ) -> Result<Self, XrError> {
        if !frequency_hz.is_finite() || frequency_hz < 0.0 {
            return Err(XrError::InvalidHaptic(
                "frequency_hz must be finite and >= 0".to_string(),
            ));
        }
        if !amplitude.is_finite() {
            return Err(XrError::InvalidHaptic(
                "amplitude must be finite".to_string(),
            ));
        }
        if !duration_sec.is_finite() || duration_sec < 0.0 {
            return Err(XrError::InvalidHaptic(
                "duration_sec must be finite and >= 0".to_string(),
            ));
        }
        let dur = duration_sec;
        Ok(Self {
            hand,
            action_name: action_name.into(),
            frequency_hz,
            amplitude: amplitude.clamp(0.0, 1.0),
            duration_sec: dur,
            remaining_sec: dur,
        })
    }

    /// Converts this XR haptic pulse to a gamepad [`RumbleEffect`] for unified dual-motor dispatch.
    #[must_use]
    pub fn to_rumble_effect(&self, pad_id: u32) -> RumbleEffect {
        let high_mix = if self.frequency_hz <= 0.0 {
            0.5
        } else {
            (self.frequency_hz / 320.0).clamp(0.1, 1.0)
        };
        let weak = (self.amplitude * high_mix).clamp(0.0, 1.0);
        let strong = (self.amplitude * (1.15 - 0.5 * high_mix)).clamp(0.0, 1.0);
        let ms = (self.remaining_sec.max(0.0) * 1000.0).round() as u32;
        RumbleEffect::new(pad_id, weak, strong, ms)
    }
}

// ============================================================================
// Part 5: XRInterface Trait & XRServer Runtime
// ============================================================================

/// Pluggable backend interface for OpenXR, native headset, or headless XR simulation.
///
/// Mirrors `XRInterface` (`servers/xr/xr_interface.h`).
pub trait XRInterface: Send + Sync + fmt::Debug {
    /// Human-readable interface identifier (e.g. `"OpenXR"`, `"SimulatedOpenXR"`).
    fn name(&self) -> &str;
    /// Initializes hardware/runtime session.
    fn initialize(&mut self) -> Result<(), XrError>;
    /// Shuts down active session.
    fn uninitialize(&mut self);
    /// Whether this interface is currently initialized and producing tracking data.
    fn is_initialized(&self) -> bool;
    /// Polls runtime events and advances backend state for a frame.
    fn poll_events(&mut self, dt_sec: f32);
    /// Supported tracking origin mode reported by the runtime.
    fn tracking_origin(&self) -> TrackingOrigin;
    /// Updates head pose snapshot if available.
    fn poll_head_pose(&mut self) -> Option<XRPose>;
    /// Per-eye asymmetric FOV reported by the runtime.
    fn eye_fov(&self, eye: XrEye) -> XrFov;
    /// Dispatches a haptic pulse to the physical backend.
    fn submit_haptic(&mut self, pulse: &XrHapticPulse);
}

/// Deterministic headless/simulated OpenXR interface useful for editor preview and CI tests.
#[derive(Clone, Debug)]
pub struct SimulatedOpenXrInterface {
    pub interface_name: String,
    initialized: bool,
    pub tracking_origin: TrackingOrigin,
    pub head_pose: XRPose,
    pub left_fov: XrFov,
    pub right_fov: XrFov,
    pub dispatched_haptics: Vec<XrHapticPulse>,
}

impl Default for SimulatedOpenXrInterface {
    fn default() -> Self {
        Self {
            interface_name: "OpenXR".to_string(),
            initialized: false,
            tracking_origin: TrackingOrigin::LocalFloor,
            head_pose: XRPose::from_transform(
                "head",
                XrTransform::new([0.0, 1.65, 0.0], [0.0, 0.0, 0.0, 1.0]),
            ),
            left_fov: XrFov::asymmetric_hmd(XrEye::Left),
            right_fov: XrFov::asymmetric_hmd(XrEye::Right),
            dispatched_haptics: Vec::new(),
        }
    }
}

impl XRInterface for SimulatedOpenXrInterface {
    fn name(&self) -> &str {
        &self.interface_name
    }

    fn initialize(&mut self) -> Result<(), XrError> {
        self.initialized = true;
        Ok(())
    }

    fn uninitialize(&mut self) {
        self.initialized = false;
    }

    fn is_initialized(&self) -> bool {
        self.initialized
    }

    fn poll_events(&mut self, dt_sec: f32) {
        if self.initialized && dt_sec > 0.0 {
            self.head_pose = self.head_pose.predict_pose(dt_sec);
        }
    }

    fn tracking_origin(&self) -> TrackingOrigin {
        self.tracking_origin
    }

    fn poll_head_pose(&mut self) -> Option<XRPose> {
        if self.initialized {
            Some(self.head_pose.clone())
        } else {
            None
        }
    }

    fn eye_fov(&self, eye: XrEye) -> XrFov {
        match eye {
            XrEye::Left => self.left_fov,
            XrEye::Right => self.right_fov,
        }
    }

    fn submit_haptic(&mut self, pulse: &XrHapticPulse) {
        self.dispatched_haptics.push(pulse.clone());
    }
}

// ============================================================================
// Part 5b: Explicit XrRuntimeBackend Contract (Host Model vs Unbound OpenXR)
// ============================================================================

/// Execution mode distinguishing a deterministic host-side XR model from a live OpenXR runtime.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub enum XrBackendExecutionMode {
    /// Deterministic pure-Rust host model for portable desktop/editor/CI execution.
    DeterministicHostModel,
    /// Live OpenXR runtime backend (`xrCreateSession`, `xrWaitFrame`, `xrLocateViews`).
    LiveOpenXrRuntime,
}

/// Per-frame timing snapshot returned by [`XrRuntimeBackend::wait_and_begin_frame`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct XrFrameTiming {
    pub frame_index: u64,
    pub predicted_display_time_ns: i64,
    pub predicted_display_period_ns: i64,
    pub should_render: bool,
}

/// Validate an [`XRPose`] strictly, rejecting non-finite positions, velocities, accelerations,
/// non-finite quaternion components, or zero-norm quaternions without panicking.
pub fn validate_xr_pose(pose: &XRPose) -> Result<XRPose, XrError> {
    if !pose.transform.position.iter().all(|c| c.is_finite()) {
        return Err(XrError::MalformedPose("position contains non-finite component"));
    }
    let q = pose.transform.orientation;
    if !q.iter().all(|c| c.is_finite()) {
        return Err(XrError::MalformedPose(
            "orientation quaternion contains non-finite component",
        ));
    }
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return Err(XrError::MalformedPose("orientation quaternion has zero norm"));
    }
    if !pose.linear_velocity.iter().all(|c| c.is_finite())
        || !pose.angular_velocity.iter().all(|c| c.is_finite())
        || !pose.linear_acceleration.iter().all(|c| c.is_finite())
        || !pose.angular_acceleration.iter().all(|c| c.is_finite())
    {
        return Err(XrError::MalformedPose(
            "kinematic velocity or acceleration contains non-finite component",
        ));
    }
    let mut clean = pose.clone();
    clean.transform.orientation = quat_normalize(q);
    Ok(clean)
}

fn validate_frame_dt(dt_sec: f32) -> Result<f32, XrError> {
    if !dt_sec.is_finite() || dt_sec < 0.0 {
        return Err(XrError::MalformedFrameInput(
            "dt_sec must be finite and >= 0",
        ));
    }
    Ok(dt_sec)
}

fn validate_view_params(
    view_index: usize,
    view_count: usize,
    lead_time_sec: f32,
    near: f32,
    far: f32,
) -> Result<XrEye, XrError> {
    if view_index >= view_count {
        return Err(XrError::ViewIndexOutOfRange {
            view_index,
            view_count,
        });
    }
    if !lead_time_sec.is_finite() || lead_time_sec < 0.0 {
        return Err(XrError::MalformedFrameInput(
            "lead_time_sec must be finite and >= 0",
        ));
    }
    if !near.is_finite() || !far.is_finite() || near <= 0.0 || far <= near {
        return Err(XrError::MalformedFrameInput(
            "clip planes must be finite with 0 < near < far",
        ));
    }
    Ok(if view_index == 0 {
        XrEye::Left
    } else {
        XrEye::Right
    })
}

/// Explicit backend contract separating a deterministic XR host model from a live OpenXR runtime.
///
/// Implementations MUST declare their [`XrBackendExecutionMode`], reject malformed pose/frame
/// inputs and out-of-range view indices without panicking, and never fabricate fake live-OpenXR
/// success when no OpenXR runtime is bound.
pub trait XrRuntimeBackend: Send + Sync + fmt::Debug {
    /// Execution mode of this XR runtime backend.
    fn execution_mode(&self) -> XrBackendExecutionMode;

    /// Host target backing this XR runtime backend.
    fn host_target(&self) -> crate::HostTarget;

    /// Begin an XR session.
    fn begin_session(&mut self) -> Result<(), XrError>;

    /// End an active XR session.
    fn end_session(&mut self);

    /// Whether an XR session is currently active.
    fn is_session_running(&self) -> bool;

    /// Wait/advance frame timing by `dt_sec`.
    fn wait_and_begin_frame(&mut self, dt_sec: f32) -> Result<XrFrameTiming, XrError>;

    /// Locate view `view_index` (`0` = Left, `1` = Right) at `lead_time_sec`.
    fn locate_view(
        &self,
        view_index: usize,
        lead_time_sec: f32,
        near: f32,
        far: f32,
        depth_range: DepthRange,
    ) -> Result<EyeViewProj, XrError>;

    /// Number of stereo views exposed by this backend (defaults to 2).
    fn view_count(&self) -> usize {
        2
    }

    /// Submit a haptic pulse to the backend.
    fn submit_haptic_pulse(&mut self, pulse: &XrHapticPulse) -> Result<(), XrError>;
}

/// Deterministic pure-Rust host model implementing [`XrRuntimeBackend`].
///
/// Always reports [`XrBackendExecutionMode::DeterministicHostModel`] and validates pose/frame/view
/// invariants with zero panics on malformed inputs.
#[derive(Clone, Debug)]
pub struct DeterministicXrHostModel {
    host: crate::HostTarget,
    session_running: bool,
    frame_index: u64,
    display_time_ns: i64,
    display_period_ns: i64,
    head_pose: XRPose,
    eye_fovs: [XrFov; 2],
    ipd_meters: f32,
    world_scale: f32,
    dispatched_haptics: Vec<XrHapticPulse>,
}

impl DeterministicXrHostModel {
    /// Construct a deterministic XR host model for `host` (default 90 Hz frame period).
    #[must_use]
    pub fn new(host: crate::HostTarget) -> Self {
        Self {
            host,
            session_running: false,
            frame_index: 0,
            display_time_ns: 0,
            display_period_ns: 11_111_111,
            head_pose: XRPose::from_transform(
                "head",
                XrTransform::new([0.0, 1.65, 0.0], [0.0, 0.0, 0.0, 1.0]),
            ),
            eye_fovs: [
                XrFov::asymmetric_hmd(XrEye::Left),
                XrFov::asymmetric_hmd(XrEye::Right),
            ],
            ipd_meters: 0.064,
            world_scale: 1.0,
            dispatched_haptics: Vec::new(),
        }
    }

    /// Set head pose with strict validation (rejects `NaN`/`Inf` and zero-norm quaternions).
    pub fn set_head_pose_checked(&mut self, pose: XRPose) -> Result<(), XrError> {
        self.head_pose = validate_xr_pose(&pose)?;
        Ok(())
    }

    /// Set head pose with non-panicking sanitization (`NaN`/`Inf`/zero-norm -> finite identity).
    pub fn set_head_pose_sanitized(&mut self, pose: XRPose) {
        self.head_pose = pose.predict_pose(0.0);
    }

    /// Current head pose snapshot.
    #[must_use]
    pub fn head_pose(&self) -> &XRPose {
        &self.head_pose
    }

    /// Haptics dispatched through this deterministic host model.
    #[must_use]
    pub fn dispatched_haptics(&self) -> &[XrHapticPulse] {
        &self.dispatched_haptics
    }
}

impl XrRuntimeBackend for DeterministicXrHostModel {
    fn execution_mode(&self) -> XrBackendExecutionMode {
        XrBackendExecutionMode::DeterministicHostModel
    }

    fn host_target(&self) -> crate::HostTarget {
        self.host
    }

    fn begin_session(&mut self) -> Result<(), XrError> {
        self.session_running = true;
        Ok(())
    }

    fn end_session(&mut self) {
        self.session_running = false;
    }

    fn is_session_running(&self) -> bool {
        self.session_running
    }

    fn wait_and_begin_frame(&mut self, dt_sec: f32) -> Result<XrFrameTiming, XrError> {
        let dt = validate_frame_dt(dt_sec)?;
        if !self.session_running {
            return Err(XrError::InitializationFailed(
                "DeterministicXrHostModel".to_string(),
                "XR session is not running".to_string(),
            ));
        }
        // Keep pose advancement and predicted display timestamp strictly on the same clock
        // (matching `XRPose::predict_pose`'s 1.0 s integration clamp).
        let effective_dt = dt.clamp(0.0, 1.0);
        let dt_ns = (f64::from(effective_dt) * 1_000_000_000.0).round() as i64;
        self.head_pose = self.head_pose.predict_pose(effective_dt);
        self.frame_index = self.frame_index.saturating_add(1);
        self.display_time_ns = self.display_time_ns.saturating_add(dt_ns);
        Ok(XrFrameTiming {
            frame_index: self.frame_index,
            predicted_display_time_ns: self.display_time_ns,
            predicted_display_period_ns: self.display_period_ns,
            should_render: true,
        })
    }

    fn locate_view(
        &self,
        view_index: usize,
        lead_time_sec: f32,
        near: f32,
        far: f32,
        depth_range: DepthRange,
    ) -> Result<EyeViewProj, XrError> {
        let eye = validate_view_params(view_index, self.view_count(), lead_time_sec, near, far)?;
        let predicted = self.head_pose.predict_pose(lead_time_sec);
        Ok(compute_eye_view_proj_with_options(
            &predicted.transform,
            eye,
            self.ipd_meters,
            self.world_scale,
            0.0,
            self.eye_fovs[eye.index()],
            near,
            far,
            depth_range,
        ))
    }

    fn submit_haptic_pulse(&mut self, pulse: &XrHapticPulse) -> Result<(), XrError> {
        if !self.session_running {
            return Err(XrError::InitializationFailed(
                "DeterministicXrHostModel".to_string(),
                "XR session is not running".to_string(),
            ));
        }
        self.dispatched_haptics.push(pulse.clone());
        Ok(())
    }
}

/// Non-pretending guard for [`XrBackendExecutionMode::LiveOpenXrRuntime`] when no live OpenXR
/// loader/runtime is bound in this build.
///
/// Validates malformed frame/view inputs first and explicitly returns
/// [`XrError::UnsupportedHost`] or [`XrError::UnboundOpenXrRuntime`] instead of faking success.
#[derive(Clone, Debug)]
pub struct UnboundOpenXrBackend {
    host: crate::HostTarget,
}

impl UnboundOpenXrBackend {
    /// Construct an unbound OpenXR guard for `host`.
    #[must_use]
    pub const fn new(host: crate::HostTarget) -> Self {
        Self { host }
    }

    fn unavailable_error(&self) -> XrError {
        if matches!(self.host, crate::HostTarget::WebGpuBrowser) {
            XrError::UnsupportedHost(self.host)
        } else {
            XrError::UnboundOpenXrRuntime
        }
    }
}

impl XrRuntimeBackend for UnboundOpenXrBackend {
    fn execution_mode(&self) -> XrBackendExecutionMode {
        XrBackendExecutionMode::LiveOpenXrRuntime
    }

    fn host_target(&self) -> crate::HostTarget {
        self.host
    }

    fn begin_session(&mut self) -> Result<(), XrError> {
        Err(self.unavailable_error())
    }

    fn end_session(&mut self) {}

    fn is_session_running(&self) -> bool {
        false
    }

    fn wait_and_begin_frame(&mut self, dt_sec: f32) -> Result<XrFrameTiming, XrError> {
        let _ = validate_frame_dt(dt_sec)?;
        Err(self.unavailable_error())
    }

    fn locate_view(
        &self,
        view_index: usize,
        lead_time_sec: f32,
        near: f32,
        far: f32,
        _depth_range: DepthRange,
    ) -> Result<EyeViewProj, XrError> {
        let _ = validate_view_params(view_index, self.view_count(), lead_time_sec, near, far)?;
        Err(self.unavailable_error())
    }

    fn submit_haptic_pulse(&mut self, _pulse: &XrHapticPulse) -> Result<(), XrError> {
        Err(self.unavailable_error())
    }
}

impl XRInterface for UnboundOpenXrBackend {
    fn name(&self) -> &str {
        "OpenXR-Unbound"
    }

    fn initialize(&mut self) -> Result<(), XrError> {
        Err(self.unavailable_error())
    }

    fn uninitialize(&mut self) {}

    fn is_initialized(&self) -> bool {
        false
    }

    fn poll_events(&mut self, _dt_sec: f32) {}

    fn tracking_origin(&self) -> TrackingOrigin {
        TrackingOrigin::LocalFloor
    }

    fn poll_head_pose(&mut self) -> Option<XRPose> {
        None
    }

    fn eye_fov(&self, eye: XrEye) -> XrFov {
        XrFov::asymmetric_hmd(eye)
    }

    fn submit_haptic(&mut self, _pulse: &XrHapticPulse) {}
}

/// Central XR server managing tracking origin, reference frame recentering, `world_scale`,
/// trackers, stereo optics/foveation, 26-joint hand trackers, OpenXR action sets, and haptics.
///
/// Mirrors `XRServer` (`servers/xr/xr_server.h`, `servers/xr/xr_server.cpp`).
#[derive(Debug)]
pub struct XRServer {
    pub tracking_origin: TrackingOrigin,
    pub play_area_bounds: Option<[f32; 2]>,
    pub world_origin: XrTransform,
    pub reference_frame: XrTransform,
    pub world_scale: f32,
    pub ipd_meters: f32,
    pub head_pose: XRPose,
    pub eye_fovs: [XrFov; 2],
    pub eye_cant_yaw_rad: [f32; 2],
    pub foveation: FoveationProfile,
    pub trackers: BTreeMap<String, XRTracker>,
    pub left_hand: XRHandTracker,
    pub right_hand: XRHandTracker,
    pub action_sets: BTreeMap<String, XrActionSet>,
    pub interaction_profiles: BTreeMap<String, XrInteractionProfile>,
    pub active_hand_profiles: [Option<String>; 2],
    action_states: BTreeMap<String, BTreeMap<String, [Option<XrActionValue>; 3]>>,
    haptic_queue: VecDeque<XrHapticPulse>,
    active_haptics: [Option<XrHapticPulse>; 2],
    interfaces: BTreeMap<String, Box<dyn XRInterface>>,
    primary_interface: Option<String>,
}

impl Default for XRServer {
    fn default() -> Self {
        Self::new()
    }
}

impl XRServer {
    /// Creates an initialized `XRServer` with sensible room-scale/stereo defaults.
    #[must_use]
    pub fn new() -> Self {
        let mut trackers = BTreeMap::new();
        trackers.insert(
            "head".to_string(),
            XRTracker::new("head", XrTrackerKind::Head),
        );
        trackers.insert(
            "left_hand".to_string(),
            XRTracker::new("left_hand", XrTrackerKind::Controller(XrHandSide::Left)),
        );
        trackers.insert(
            "right_hand".to_string(),
            XRTracker::new("right_hand", XrTrackerKind::Controller(XrHandSide::Right)),
        );

        Self {
            tracking_origin: TrackingOrigin::Stage,
            play_area_bounds: Some([2.0, 2.0]),
            world_origin: XrTransform::IDENTITY,
            reference_frame: XrTransform::IDENTITY,
            world_scale: 1.0,
            ipd_meters: 0.064,
            head_pose: XRPose::from_transform(
                "head",
                XrTransform::new([0.0, 1.65, 0.0], [0.0, 0.0, 0.0, 1.0]),
            ),
            eye_fovs: [
                XrFov::asymmetric_hmd(XrEye::Left),
                XrFov::asymmetric_hmd(XrEye::Right),
            ],
            eye_cant_yaw_rad: [0.0, 0.0],
            foveation: FoveationProfile::default(),
            trackers,
            left_hand: XRHandTracker::new(XrHandSide::Left),
            right_hand: XRHandTracker::new(XrHandSide::Right),
            action_sets: BTreeMap::new(),
            interaction_profiles: BTreeMap::new(),
            active_hand_profiles: [None, None],
            action_states: BTreeMap::new(),
            haptic_queue: VecDeque::new(),
            active_haptics: [None, None],
            interfaces: BTreeMap::new(),
            primary_interface: None,
        }
    }

    pub fn set_world_scale(&mut self, scale: f32) -> Result<(), XrError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(XrError::InvalidWorldScale(scale));
        }
        self.world_scale = scale;
        Ok(())
    }

    pub fn set_ipd_meters(&mut self, ipd_meters: f32) -> Result<(), XrError> {
        if !ipd_meters.is_finite() || ipd_meters < 0.0 {
            return Err(XrError::InvalidIpd(ipd_meters));
        }
        self.ipd_meters = ipd_meters;
        Ok(())
    }

    pub fn set_tracking_origin(
        &mut self,
        origin: TrackingOrigin,
        play_area_bounds: Option<[f32; 2]>,
    ) {
        self.tracking_origin = origin;
        self.play_area_bounds = play_area_bounds;
    }

    /// Registers an [`XRInterface`] backend and optionally selects it as primary.
    pub fn add_interface(
        &mut self,
        interface: Box<dyn XRInterface>,
        make_primary: bool,
    ) -> Result<(), XrError> {
        let name = interface.name().to_string();
        self.interfaces.insert(name.clone(), interface);
        if make_primary || self.primary_interface.is_none() {
            self.primary_interface = Some(name);
        }
        Ok(())
    }

    /// Initializes the primary registered [`XRInterface`].
    pub fn initialize_primary_interface(&mut self) -> Result<(), XrError> {
        let name = self
            .primary_interface
            .clone()
            .ok_or_else(|| XrError::InterfaceNotFound("<none>".to_string()))?;
        let iface = self
            .interfaces
            .get_mut(&name)
            .ok_or(XrError::InterfaceNotFound(name))?;
        iface.initialize()?;
        self.tracking_origin = iface.tracking_origin();
        self.eye_fovs = [iface.eye_fov(XrEye::Left), iface.eye_fov(XrEye::Right)];
        if let Some(head) = iface.poll_head_pose() {
            self.head_pose = head;
        }
        Ok(())
    }

    /// Polls primary [`XRInterface`], updates head pose, advances active haptics, and syncs [`InputServer`].
    pub fn process_frame(&mut self, dt_sec: f32, input_server: Option<&mut InputServer>) {
        if let Some(primary_name) = self.primary_interface.clone()
            && let Some(iface) = self.interfaces.get_mut(&primary_name)
            && iface.is_initialized()
        {
            iface.poll_events(dt_sec);
            if let Some(head) = iface.poll_head_pose() {
                self.head_pose = head.clone();
                if let Some(head_tracker) = self.trackers.get_mut("head") {
                    head_tracker.set_pose("default", head);
                }
            }
            while let Some(pulse) = self.haptic_queue.pop_front() {
                iface.submit_haptic(&pulse);
                let slot = match pulse.hand {
                    XrHandSide::Left => 0,
                    XrHandSide::Right => 1,
                };
                self.active_haptics[slot] = Some(pulse);
            }
        }
        let _ = self.tick_haptics_only(dt_sec);
        if let Some(server) = input_server {
            self.sync_inputs_to_server(server);
        }
    }

    /// Recenters tracking XZ (and optionally Y height and heading yaw) around the current head pose.
    ///
    /// Mirrors `XRServer::center_on_hmd` (`servers/xr/xr_server.cpp`).
    pub fn center_on_hmd(&mut self, keep_height: bool, recenter_yaw: bool) {
        let q = quat_normalize(self.head_pose.transform.orientation);
        let ref_rot = if recenter_yaw {
            // Project HMD local forward (-Z) onto XZ plane to isolate heading yaw
            let fwd = quat_rotate_vec3(q, [0.0, 0.0, -1.0]);
            let horiz_len_sq = fwd[0] * fwd[0] + fwd[2] * fwd[2];
            if horiz_len_sq > 1e-8 {
                let yaw = (-fwd[0]).atan2(-fwd[2]);
                quat_from_axis_angle([0.0, 1.0, 0.0], -yaw)
            } else {
                [0.0, 0.0, 0.0, 1.0]
            }
        } else {
            [0.0, 0.0, 0.0, 1.0]
        };

        let scaled_pos = vec3_scale(self.head_pose.transform.position, self.world_scale);
        let rotated_pos = quat_rotate_vec3(ref_rot, scaled_pos);
        let ref_pos = [
            -rotated_pos[0],
            if keep_height { 0.0 } else { -rotated_pos[1] },
            -rotated_pos[2],
        ];
        self.reference_frame = XrTransform::new(ref_pos, ref_rot);
    }

    /// Applies `world_scale`, `reference_frame`, and `world_origin` to a tracking-space [`XRPose`].
    #[must_use]
    pub fn to_world_pose(&self, tracking_pose: &XRPose) -> XRPose {
        let scaled_local = XrTransform::new(
            vec3_scale(tracking_pose.transform.position, self.world_scale),
            tracking_pose.transform.orientation,
        );
        let ref_applied = self.reference_frame.mul(&scaled_local);
        let world_transform = self.world_origin.mul(&ref_applied);

        let vel_rot = quat_normalize(quat_mul(
            self.world_origin.orientation,
            self.reference_frame.orientation,
        ));
        let world_lin_vel = quat_rotate_vec3(
            vel_rot,
            vec3_scale(tracking_pose.linear_velocity, self.world_scale),
        );
        let world_ang_vel = quat_rotate_vec3(vel_rot, tracking_pose.angular_velocity);
        let world_lin_acc = quat_rotate_vec3(
            vel_rot,
            vec3_scale(tracking_pose.linear_acceleration, self.world_scale),
        );
        let world_ang_acc = quat_rotate_vec3(vel_rot, tracking_pose.angular_acceleration);

        XRPose {
            name: tracking_pose.name.clone(),
            transform: world_transform,
            linear_velocity: world_lin_vel,
            angular_velocity: world_ang_vel,
            linear_acceleration: world_lin_acc,
            angular_acceleration: world_ang_acc,
            confidence: tracking_pose.confidence,
            has_tracking_data: tracking_pose.has_tracking_data,
        }
    }

    /// Predicts the HMD pose at `lead_time_sec` and returns its world-space [`XRPose`].
    #[must_use]
    pub fn predict_head_world_pose(&self, lead_time_sec: f32) -> XRPose {
        let predicted = self.head_pose.predict_pose(lead_time_sec);
        self.to_world_pose(&predicted)
    }

    /// Computes both `[Left, Right]` stereo eye view-projection matrices from predicted head pose.
    #[must_use]
    pub fn compute_stereo_views(
        &self,
        lead_time_sec: f32,
        near: f32,
        far: f32,
        depth_range: DepthRange,
    ) -> [EyeViewProj; 2] {
        let head_world = self.predict_head_world_pose(lead_time_sec).transform;
        let left = compute_eye_view_proj_with_options(
            &head_world,
            XrEye::Left,
            self.ipd_meters,
            self.world_scale,
            self.eye_cant_yaw_rad[0],
            self.eye_fovs[0],
            near,
            far,
            depth_range,
        );
        let right = compute_eye_view_proj_with_options(
            &head_world,
            XrEye::Right,
            self.ipd_meters,
            self.world_scale,
            self.eye_cant_yaw_rad[1],
            self.eye_fovs[1],
            near,
            far,
            depth_range,
        );
        [left, right]
    }

    pub fn add_tracker(&mut self, tracker: XRTracker) {
        self.trackers.insert(tracker.name.clone(), tracker);
    }

    #[must_use]
    pub fn get_tracker(&self, name: &str) -> Option<&XRTracker> {
        self.trackers.get(name)
    }

    pub fn get_tracker_mut(&mut self, name: &str) -> Option<&mut XRTracker> {
        self.trackers.get_mut(name)
    }

    #[must_use]
    pub fn hand_tracker(&self, hand: XrHandSide) -> &XRHandTracker {
        match hand {
            XrHandSide::Left => &self.left_hand,
            XrHandSide::Right => &self.right_hand,
        }
    }

    pub fn hand_tracker_mut(&mut self, hand: XrHandSide) -> &mut XRHandTracker {
        match hand {
            XrHandSide::Left => &mut self.left_hand,
            XrHandSide::Right => &mut self.right_hand,
        }
    }

    // ------------------------------------------------------------------------
    // Action Sets, Interaction Profiles & InputMap / InputServer Synchronization
    // ------------------------------------------------------------------------

    pub fn register_action_set(&mut self, set: XrActionSet) {
        self.action_sets.insert(set.name.clone(), set);
    }

    pub fn register_interaction_profile(&mut self, profile: XrInteractionProfile) {
        self.interaction_profiles
            .insert(profile.profile_path.clone(), profile);
    }

    pub fn activate_interaction_profile(
        &mut self,
        hand: XrHandSide,
        profile_path: impl Into<String>,
    ) {
        let idx = match hand {
            XrHandSide::Left => 0,
            XrHandSide::Right => 1,
        };
        self.active_hand_profiles[idx] = Some(profile_path.into());
    }

    /// Registers all OpenXR actions and active interaction profile triggers onto a [`InputMap`].
    pub fn sync_actions_to_input_map(&self, input_map: &mut InputMap) {
        for set in self.action_sets.values() {
            if !set.enabled {
                continue;
            }
            for spec in set.actions.values() {
                if !matches!(spec.action_type, XrActionType::Pose | XrActionType::Haptic) {
                    input_map.add_action(&spec.name, spec.deadzone);
                }
            }
        }

        for profile in self.interaction_profiles.values() {
            for binding in &profile.bindings {
                let Some(set) = self.action_sets.get(&binding.action_set) else {
                    continue;
                };
                if !set.enabled {
                    continue;
                }
                let dz = set
                    .actions
                    .get(&binding.action_name)
                    .map_or(0.15, |a| a.deadzone);

                if let Some([neg_x, pos_x, neg_y, pos_y]) = &binding.vector_axis_actions {
                    let pad = binding.hand.map(XrHandSide::default_pad_id);
                    let (ax, ay) = match binding.hand {
                        Some(XrHandSide::Right) => {
                            (GamepadAxisId::RightStickX, GamepadAxisId::RightStickY)
                        }
                        _ => (GamepadAxisId::LeftStickX, GamepadAxisId::LeftStickY),
                    };
                    input_map.add_action(neg_x, dz);
                    input_map.action_add_trigger(neg_x, InputTrigger::gamepad_axis(pad, ax, -1.0));
                    input_map.add_action(pos_x, dz);
                    input_map.action_add_trigger(pos_x, InputTrigger::gamepad_axis(pad, ax, 1.0));
                    input_map.add_action(neg_y, dz);
                    input_map.action_add_trigger(neg_y, InputTrigger::gamepad_axis(pad, ay, -1.0));
                    input_map.add_action(pos_y, dz);
                    input_map.action_add_trigger(pos_y, InputTrigger::gamepad_axis(pad, ay, 1.0));
                }

                input_map.add_action(&binding.action_name, dz);
                for trigger in &binding.input_triggers {
                    input_map.action_add_trigger(&binding.action_name, trigger.clone());
                }
            }
        }
    }

    #[inline]
    const fn action_hand_slot(hand: Option<XrHandSide>) -> usize {
        match hand {
            None => 0,
            Some(XrHandSide::Left) => 1,
            Some(XrHandSide::Right) => 2,
        }
    }

    /// Updates a runtime OpenXR action value (e.g. from OpenXR controller polling or simulation).
    pub fn set_action_value(
        &mut self,
        action_set: impl Into<String>,
        action_name: impl Into<String>,
        hand: Option<XrHandSide>,
        value: XrActionValue,
    ) -> Result<(), XrError> {
        let set_key = action_set.into();
        let act_key = action_name.into();
        if !self
            .action_sets
            .get(&set_key)
            .is_some_and(|s| s.actions.contains_key(&act_key))
        {
            return Err(XrError::UnknownAction(set_key, act_key));
        }
        let slot = Self::action_hand_slot(hand);
        if let Some(set_map) = self.action_states.get_mut(&set_key) {
            if let Some(slots) = set_map.get_mut(&act_key) {
                slots[slot] = Some(value);
            } else {
                let mut slots = [None, None, None];
                slots[slot] = Some(value);
                set_map.insert(act_key, slots);
            }
        } else {
            let mut set_map = BTreeMap::new();
            let mut slots = [None, None, None];
            slots[slot] = Some(value);
            set_map.insert(act_key, slots);
            self.action_states.insert(set_key, set_map);
        }
        Ok(())
    }

    /// Zero-allocation steady-state update of an already-registered runtime OpenXR action value.
    pub fn set_action_value_borrowed(
        &mut self,
        action_set: &str,
        action_name: &str,
        hand: Option<XrHandSide>,
        value: XrActionValue,
    ) -> Result<(), XrError> {
        if !self
            .action_sets
            .get(action_set)
            .is_some_and(|s| s.actions.contains_key(action_name))
        {
            return Err(XrError::UnknownAction(
                action_set.to_string(),
                action_name.to_string(),
            ));
        }
        let slot = Self::action_hand_slot(hand);
        if let Some(set_map) = self.action_states.get_mut(action_set) {
            if let Some(slots) = set_map.get_mut(action_name) {
                slots[slot] = Some(value);
                return Ok(());
            }
            let mut slots = [None, None, None];
            slots[slot] = Some(value);
            set_map.insert(action_name.to_string(), slots);
            return Ok(());
        }
        let mut set_map = BTreeMap::new();
        let mut slots = [None, None, None];
        slots[slot] = Some(value);
        set_map.insert(action_name.to_string(), slots);
        self.action_states.insert(action_set.to_string(), set_map);
        Ok(())
    }

    #[must_use]
    pub fn get_action_value(
        &self,
        action_set: &str,
        action_name: &str,
        hand: Option<XrHandSide>,
    ) -> Option<&XrActionValue> {
        let slots = self.action_states.get(action_set)?.get(action_name)?;
        slots[Self::action_hand_slot(hand)].as_ref()
    }

    fn apply_profile_to_server(&self, profile: &XrInteractionProfile, server: &mut InputServer) {
        for binding in &profile.bindings {
            let Some(set) = self.action_sets.get(binding.action_set.as_str()) else {
                continue;
            };
            if !set.enabled {
                continue;
            }
            let Some(slots) = self
                .action_states
                .get(binding.action_set.as_str())
                .and_then(|set_map| set_map.get(binding.action_name.as_str()))
            else {
                continue;
            };
            let hand_idx = Self::action_hand_slot(binding.hand);
            let Some(val) = slots[hand_idx].as_ref().or(slots[0].as_ref()) else {
                continue;
            };

            let pad = binding.hand.map_or(XR_PAD_LEFT, XrHandSide::default_pad_id);
            let dz = set
                .actions
                .get(binding.action_name.as_str())
                .map_or(0.0, |a| a.deadzone);

            match *val {
                XrActionValue::Bool(pressed) => {
                    for trig in &binding.input_triggers {
                        if let InputTrigger::GamepadButton { button, .. } = *trig {
                            server.feed_event_batched(InputEvent::GamepadButton {
                                pad,
                                button,
                                pressed,
                                strength: if pressed { 1.0 } else { 0.0 },
                            });
                        }
                    }
                }
                XrActionValue::Float(strength) => {
                    let clean = if strength.is_finite() {
                        strength.clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let pressed = clean >= dz && clean > 0.0;
                    for trig in &binding.input_triggers {
                        if let InputTrigger::GamepadButton { button, .. } = *trig {
                            server.feed_event_batched(InputEvent::GamepadButton {
                                pad,
                                button,
                                pressed,
                                strength: clean,
                            });
                        }
                    }
                }
                XrActionValue::Vector2(xy) => {
                    let (ax, ay) = match binding.hand {
                        Some(XrHandSide::Right) => {
                            (GamepadAxisId::RightStickX, GamepadAxisId::RightStickY)
                        }
                        _ => (GamepadAxisId::LeftStickX, GamepadAxisId::LeftStickY),
                    };
                    let vx = if xy[0].is_finite() {
                        xy[0].clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    let vy = if xy[1].is_finite() {
                        xy[1].clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    server.feed_event_batched(InputEvent::GamepadAxis {
                        pad,
                        axis: ax,
                        value: vx,
                    });
                    server.feed_event_batched(InputEvent::GamepadAxis {
                        pad,
                        axis: ay,
                        value: vy,
                    });
                }
                XrActionValue::Pose(_) => {}
            }
        }
    }

    /// Translates active OpenXR action samples through bound [`XrInteractionProfile`] triggers
    /// into batched [`InputEvent`] updates inside [`InputServer`] with zero steady-state heap
    /// allocations and a single dirty-action flush per frame.
    pub fn sync_inputs_to_server(&self, server: &mut InputServer) {
        let mut active: [Option<&XrInteractionProfile>; 2] = [None, None];
        let mut active_len = 0usize;
        for active_path in self.active_hand_profiles.iter().flatten() {
            if let Some(p) = self.interaction_profiles.get(active_path.as_str())
                && !active[..active_len]
                    .iter()
                    .flatten()
                    .any(|x| x.profile_path == p.profile_path)
            {
                active[active_len] = Some(p);
                active_len += 1;
            }
        }

        if active_len > 0 {
            for profile in active[..active_len].iter().flatten() {
                self.apply_profile_to_server(profile, server);
            }
        } else {
            for profile in self.interaction_profiles.values() {
                self.apply_profile_to_server(profile, server);
            }
        }
        server.flush_batched_events();
    }

    // ------------------------------------------------------------------------
    // Haptic Pulse Queue
    // ------------------------------------------------------------------------

    pub fn queue_haptic(&mut self, pulse: XrHapticPulse) {
        self.haptic_queue.push_back(pulse);
    }

    pub fn trigger_haptic_pulse(
        &mut self,
        hand: XrHandSide,
        action_name: impl Into<String>,
        frequency_hz: f32,
        amplitude: f32,
        duration_sec: f32,
    ) -> Result<(), XrError> {
        let pulse = XrHapticPulse::new(hand, action_name, frequency_hz, amplitude, duration_sec)?;
        self.haptic_queue.push_back(pulse);
        Ok(())
    }

    pub fn pop_haptic(&mut self) -> Option<XrHapticPulse> {
        self.haptic_queue.pop_front()
    }

    #[must_use]
    pub fn pending_haptic_count(&self) -> usize {
        self.haptic_queue.len()
    }

    pub fn drain_haptics(&mut self) -> Vec<XrHapticPulse> {
        self.haptic_queue.drain(..).collect()
    }

    /// Consumes queued haptics into per-hand active slots and advances active timers by `dt_sec`.
    /// Returns active left/right haptic outputs for this frame.
    pub fn tick_haptics(&mut self, dt_sec: f32) -> [Option<XrHapticPulse>; 2] {
        while let Some(pulse) = self.haptic_queue.pop_front() {
            let slot = match pulse.hand {
                XrHandSide::Left => 0,
                XrHandSide::Right => 1,
            };
            self.active_haptics[slot] = Some(pulse);
        }
        self.tick_haptics_only(dt_sec)
    }

    fn tick_haptics_only(&mut self, dt_sec: f32) -> [Option<XrHapticPulse>; 2] {
        let dt = if dt_sec.is_finite() && dt_sec > 0.0 {
            dt_sec
        } else {
            0.0
        };
        let active_snapshot = self.active_haptics.clone();
        for slot in &mut self.active_haptics {
            if let Some(pulse) = slot {
                pulse.remaining_sec -= dt;
                if pulse.remaining_sec <= 0.0 {
                    *slot = None;
                }
            }
        }
        active_snapshot
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_PI_2, PI};

    fn assert_approx(a: f32, b: f32, eps: f32, msg: &str) {
        assert!(
            (a - b).abs() <= eps,
            "{msg}: expected {b}, got {a} (diff {})",
            (a - b).abs()
        );
    }

    #[test]
    fn tracking_origin_world_scale_recenter_and_pose_prediction() {
        let mut server = XRServer::new();
        server.set_tracking_origin(TrackingOrigin::Bounded, Some([3.2, 2.8]));
        assert_eq!(server.tracking_origin, TrackingOrigin::Bounded);
        assert_eq!(server.play_area_bounds, Some([3.2, 2.8]));

        // Simulate HMD rotated +90 deg around Y (facing -X), standing at (2.0, 1.7, -1.5),
        // moving along -X at 2.0 m/s and rotating around Y at pi/2 rad/s.
        let q_90_y = quat_from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_2);
        server.head_pose = XRPose {
            name: "head".to_string(),
            transform: XrTransform::new([2.0, 1.7, -1.5], q_90_y),
            linear_velocity: [-2.0, 0.0, 0.0],
            angular_velocity: [0.0, FRAC_PI_2, 0.0],
            linear_acceleration: [0.0, 0.0, 0.0],
            angular_acceleration: [0.0, 0.0, 0.0],
            confidence: XrTrackingConfidence::High,
            has_tracking_data: true,
        };

        // Predict 0.5 seconds ahead: position (-2*0.5 = -1.0 -> x=1.0), orientation +45 deg (+90+45=135 deg)
        let pred = server.head_pose.predict_pose(0.5);
        assert_approx(pred.transform.position[0], 1.0, 1e-4, "predicted x");
        assert_approx(pred.transform.position[1], 1.7, 1e-4, "predicted y");
        assert_approx(pred.transform.position[2], -1.5, 1e-4, "predicted z");

        let fwd_pred = quat_rotate_vec3(pred.transform.orientation, [0.0, 0.0, -1.0]);
        let expected_angle = 0.75 * PI; // 135 deg CCW around +Y rotates -Z to (-sin(135), 0, -cos(135))
        assert_approx(
            fwd_pred[0],
            -expected_angle.sin(),
            1e-4,
            "predicted forward x",
        );
        assert_approx(
            fwd_pred[2],
            -expected_angle.cos(),
            1e-4,
            "predicted forward z",
        );

        // Apply world_scale = 2.0 and recenter XZ + yaw while keeping height
        server.set_world_scale(2.0).unwrap();
        server.center_on_hmd(true, true);

        let recentered = server.to_world_pose(&server.head_pose);
        assert_approx(recentered.transform.position[0], 0.0, 1e-4, "recentered x");
        assert_approx(
            recentered.transform.position[1],
            3.4,
            1e-4,
            "recentered y preserves scaled height",
        );
        assert_approx(recentered.transform.position[2], 0.0, 1e-4, "recentered z");
        let recentered_fwd = quat_rotate_vec3(recentered.transform.orientation, [0.0, 0.0, -1.0]);
        assert_approx(recentered_fwd[0], 0.0, 1e-4, "recentered forward x");
        assert_approx(recentered_fwd[2], -1.0, 1e-4, "recentered forward -Z");

        // Recenter without keep_height should put head world position cleanly at (0, 0, 0)
        server.center_on_hmd(false, true);
        let floor_recentered = server.to_world_pose(&server.head_pose);
        assert_approx(
            floor_recentered.transform.position[1],
            0.0,
            1e-4,
            "floor recentered y",
        );
    }

    #[test]
    fn asymmetric_off_axis_stereo_ipd_disparity_and_foveation_mask() {
        let head = XrTransform::new([0.0, 1.7, 0.0], [0.0, 0.0, 0.0, 1.0]);
        let ipd = 0.064;
        let world_scale = 1.5;
        let left_fov = XrFov::asymmetric_hmd(XrEye::Left);
        let right_fov = XrFov::asymmetric_hmd(XrEye::Right);

        let left_view =
            compute_eye_view_proj(&head, XrEye::Left, ipd, world_scale, left_fov, 0.1, 100.0);
        let right_view =
            compute_eye_view_proj(&head, XrEye::Right, ipd, world_scale, right_fov, 0.1, 100.0);

        // Inter-eye distance must equal ipd * world_scale
        let eye_sep = vec3_sub(
            right_view.eye_world_pose.position,
            left_view.eye_world_pose.position,
        );
        assert_approx(eye_sep[0], ipd * world_scale, 1e-5, "scaled IPD separation");

        // Verify exact asymmetric frustum edges map to NDC +/- 1.0 on a plane d = 5.0 ahead of left eye
        let d = 5.0_f32;
        let [tl, tr, tu, td] = left_fov.tangents();
        let eye_p = left_view.eye_world_pose.position;
        let top_right_world = [eye_p[0] + tr * d, eye_p[1] + tu * d, eye_p[2] - d];
        let bot_left_world = [eye_p[0] + tl * d, eye_p[1] + td * d, eye_p[2] - d];
        let ndc_tr = left_view.project_world_point(top_right_world).unwrap();
        let ndc_bl = left_view.project_world_point(bot_left_world).unwrap();
        assert_approx(ndc_tr[0], 1.0, 1e-4, "left frustum right edge NDC");
        assert_approx(ndc_tr[1], 1.0, 1e-4, "left frustum top edge NDC");
        assert_approx(ndc_bl[0], -1.0, 1e-4, "left frustum left edge NDC");
        assert_approx(ndc_bl[1], -1.0, 1e-4, "left frustum bottom edge NDC");

        // Verify horizontal stereo disparity on centered object 2m in front of head:
        // Left eye sees the object shifted rightward in NDC vs Right eye (x_ndc_left > x_ndc_right).
        let target = [0.0, 1.7, -2.0];
        let ndc_l = left_view.project_world_point(target).unwrap();
        let ndc_r = right_view.project_world_point(target).unwrap();
        assert!(
            ndc_l[0] > ndc_r[0],
            "expected positive stereo horizontal disparity (left NDC x={} > right NDC x={})",
            ndc_l[0],
            ndc_r[0]
        );

        // Reverse-Z depth check: point at near maps to 1.0, point at far maps to 0.0
        let rev_view = compute_eye_view_proj_with_options(
            &head,
            XrEye::Left,
            ipd,
            1.0,
            0.0,
            left_fov,
            0.1,
            100.0,
            DepthRange::ReverseZeroToOne,
        );
        let lp = rev_view.eye_world_pose.position;
        let near_ndc = rev_view
            .project_world_point([lp[0], lp[1], lp[2] - 0.1])
            .unwrap();
        let far_ndc = rev_view
            .project_world_point([lp[0], lp[1], lp[2] - 100.0])
            .unwrap();
        assert_approx(near_ndc[2], 1.0, 1e-4, "reverse-Z near depth");
        assert_approx(far_ndc[2], 0.0, 1e-4, "reverse-Z far depth");

        // VRS gaze-focus mask: off-center eye gaze shifts Rate1x1 fovea and reduces total workload
        let fov = XrFov::symmetric(FRAC_PI_2, FRAC_PI_2);
        let gaze_uv = FoveationProfile::gaze_ray_to_uv(&fov, [0.5, 0.25, -1.0]).unwrap();
        assert!(gaze_uv[0] > 0.7 && gaze_uv[1] > 0.6);

        let none_mask =
            FoveationProfile::new(FoveationLevel::None, false).generate_vrs_mask(16, 16, None);
        assert_approx(
            none_mask.estimated_shading_ratio(),
            1.0,
            1e-5,
            "none foveation ratio",
        );

        let high_mask = FoveationProfile::new(FoveationLevel::High, true).generate_vrs_mask(
            16,
            16,
            Some(gaze_uv),
        );
        assert!(high_mask.estimated_shading_ratio() < 0.45);
        assert_eq!(high_mask.rate_at(12, 10), Some(ShadingRate::Rate1x1));
        assert_ne!(high_mask.rate_at(0, 0), Some(ShadingRate::Rate1x1));
    }

    #[test]
    fn hand_tracker_26_joints_curl_pinch_and_grip_metrics() {
        assert_eq!(XrHandJoint::ALL.len(), 26);
        assert_eq!(XrHandJoint::from_index(25), Some(XrHandJoint::LittleTip));
        assert_eq!(XrHandJoint::from_index(26), None);
        assert_eq!(XrHandJoint::Palm.parent(), Some(XrHandJoint::Wrist));
        assert_eq!(
            XrHandJoint::IndexTip.parent(),
            Some(XrHandJoint::IndexDistal)
        );
        assert_eq!(XrHandJoint::IndexTip.finger(), Some(XrFinger::Index));

        let open = XRHandTracker::synthetic_pose(
            XrHandSide::Right,
            [0.2, 1.2, -0.4],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            false,
        );
        assert_approx(open.tracking_confidence(), 1.0, 1e-6, "full confidence");
        assert!(open.finger_curl(XrFinger::Index) < 0.05);
        assert!(open.grip_strength() < 0.05);
        assert!(open.pinch_strength(XrFinger::Index) < 0.15);

        let pinch = XRHandTracker::synthetic_pose(
            XrHandSide::Right,
            [0.2, 1.2, -0.4],
            [0.35, 0.40, 0.05, 0.05, 0.05],
            true,
        );
        assert!(
            pinch.pinch_strength(XrFinger::Index) > 0.85,
            "expected high pinch strength, got {}",
            pinch.pinch_strength(XrFinger::Index)
        );
        assert!(pinch.grip_strength() < 0.35);

        let fist = XRHandTracker::synthetic_pose(
            XrHandSide::Left,
            [-0.2, 1.2, -0.4],
            [0.9, 1.0, 1.0, 1.0, 1.0],
            false,
        );
        assert!(
            fist.finger_curl(XrFinger::Middle) > 0.80,
            "expected middle curl > 0.80, got {}",
            fist.finger_curl(XrFinger::Middle)
        );
        assert!(
            fist.grip_strength() > 0.80,
            "expected fist grip > 0.80, got {}",
            fist.grip_strength()
        );
    }

    #[test]
    fn openxr_action_sets_interaction_profiles_input_map_and_haptics() {
        let mut server = XRServer::new();

        let mut gameplay = XrActionSet::new("gameplay", 1);
        gameplay.add_action(XrActionSpec::new("trigger", XrActionType::Float).with_deadzone(0.1));
        gameplay.add_action(XrActionSpec::new("grip", XrActionType::Float).with_deadzone(0.1));
        gameplay.add_action(XrActionSpec::new("primary_click", XrActionType::Bool));
        gameplay.add_action(XrActionSpec::new("move", XrActionType::Vector2).with_deadzone(0.15));
        gameplay.add_action(XrActionSpec::new("haptic_pulse", XrActionType::Haptic));
        server.register_action_set(gameplay);

        let oculus = XrInteractionProfile::oculus_touch_default();
        server.register_interaction_profile(oculus.clone());
        server.activate_interaction_profile(XrHandSide::Left, oculus.profile_path.clone());
        server.activate_interaction_profile(XrHandSide::Right, oculus.profile_path);

        let mut input_map = InputMap::new();
        server.sync_actions_to_input_map(&mut input_map);
        assert!(input_map.has_action("trigger"));
        assert!(input_map.has_action("primary_click"));
        assert!(input_map.has_action("move_left"));
        assert!(input_map.has_action("move_up"));

        let mut input_server = InputServer::new(input_map);
        input_server.begin_frame();

        server
            .set_action_value(
                "gameplay",
                "trigger",
                Some(XrHandSide::Right),
                XrActionValue::Float(0.85),
            )
            .unwrap();
        server
            .set_action_value(
                "gameplay",
                "primary_click",
                Some(XrHandSide::Right),
                XrActionValue::Bool(true),
            )
            .unwrap();
        server
            .set_action_value(
                "gameplay",
                "move",
                Some(XrHandSide::Left),
                XrActionValue::Vector2([0.6, 0.8]),
            )
            .unwrap();

        server.sync_inputs_to_server(&mut input_server);

        assert!(input_server.is_action_just_pressed("primary_click"));
        assert!(input_server.is_action_pressed("trigger"));
        assert_approx(
            input_server.get_action_strength("trigger"),
            0.85,
            1e-5,
            "XR analog trigger mapped through InputServer",
        );
        let move_vec =
            input_server.get_vector("move_left", "move_right", "move_down", "move_up", 0.1);
        assert!(move_vec[0] > 0.4 && move_vec[1] > 0.5);
        let mag = (move_vec[0] * move_vec[0] + move_vec[1] * move_vec[1]).sqrt();
        assert_approx(mag, 1.0, 1e-4, "XR vector unit clamped");

        // Haptic pulse queue, RumbleEffect conversion, and tick expiration
        server
            .trigger_haptic_pulse(XrHandSide::Right, "haptic_pulse", 160.0, 0.75, 0.05)
            .unwrap();
        assert_eq!(server.pending_haptic_count(), 1);

        let active = server.tick_haptics(0.03);
        let right_pulse = active[1].as_ref().expect("right haptic active");
        let rumble = right_pulse.to_rumble_effect(XR_PAD_RIGHT);
        assert_eq!(rumble.pad, XR_PAD_RIGHT);
        assert!(rumble.weak_magnitude > 0.2 && rumble.strong_magnitude > 0.4);
        assert_eq!(rumble.duration_ms, 50);

        let active_step2 = server.tick_haptics(0.03);
        assert!(active_step2[1].is_some());
        let active_step3 = server.tick_haptics(0.01);
        assert!(active_step3[1].is_none(), "haptic should expire after 50ms");
    }

    #[test]
    fn xr_interface_registration_and_frame_poll() {
        let mut server = XRServer::new();
        let mut sim = SimulatedOpenXrInterface::default();
        sim.head_pose.linear_velocity = [1.0, 0.0, 0.0];
        server.add_interface(Box::new(sim), true).unwrap();
        server.initialize_primary_interface().unwrap();

        assert_eq!(server.tracking_origin, TrackingOrigin::LocalFloor);
        server
            .trigger_haptic_pulse(XrHandSide::Left, "haptic", 0.0, 0.5, 0.02)
            .unwrap();

        let initial_x = server.head_pose.transform.position[0];
        server.process_frame(0.1, None);
        assert_approx(
            server.head_pose.transform.position[0],
            initial_x + 0.1,
            1e-5,
            "interface frame poll advances head pose",
        );
        assert_eq!(
            server.pending_haptic_count(),
            0,
            "process_frame submits queued haptics to primary XRInterface"
        );
    }

    #[test]
    fn xr_pose_predict_sanitizes_non_finite_inputs() {
        let dirty = XRPose {
            name: "dirty".to_string(),
            transform: XrTransform::new(
                [f32::NAN, f32::INFINITY, 1.5],
                [f32::NAN, 0.0, 0.0, f32::INFINITY],
            ),
            linear_velocity: [f32::INFINITY, -2.0, f32::NAN],
            angular_velocity: [f32::NAN, 0.5, f32::NEG_INFINITY],
            linear_acceleration: [f32::NAN, f32::INFINITY, 1.0],
            angular_acceleration: [f32::INFINITY, f32::NAN, -1.0],
            confidence: XrTrackingConfidence::Low,
            has_tracking_data: true,
        };

        for lead in [f32::NAN, 0.0, 0.05] {
            let p = dirty.predict_pose(lead);
            assert!(p.transform.position.iter().all(|c| c.is_finite()));
            assert!(p.transform.orientation.iter().all(|c| c.is_finite()));
            assert!(p.linear_velocity.iter().all(|c| c.is_finite()));
            assert!(p.angular_velocity.iter().all(|c| c.is_finite()));
            assert!(p.linear_acceleration.iter().all(|c| c.is_finite()));
            assert!(p.angular_acceleration.iter().all(|c| c.is_finite()));
        }
    }

    #[test]
    fn xr_runtime_backend_separates_host_model_from_unbound_openxr_and_guards_malformed_inputs() {
        let mut host = DeterministicXrHostModel::new(crate::HostTarget::MacOsAppleSilicon);
        assert_eq!(
            host.execution_mode(),
            XrBackendExecutionMode::DeterministicHostModel
        );
        assert!(!host.is_session_running());
        assert!(host.wait_and_begin_frame(0.011).is_err());

        // Malformed poses rejected cleanly without panicking
        let nan_quat_pose = XRPose::from_transform(
            "bad_nan",
            XrTransform {
                position: [0.0, 1.6, 0.0],
                orientation: [f32::NAN, 0.0, 0.0, 1.0],
            },
        );
        assert!(matches!(
            host.set_head_pose_checked(nan_quat_pose.clone()),
            Err(XrError::MalformedPose(_))
        ));

        let zero_norm_pose = XRPose::from_transform(
            "bad_zero",
            XrTransform {
                position: [0.0, 1.6, 0.0],
                orientation: [0.0, 0.0, 0.0, 0.0],
            },
        );
        assert!(matches!(
            host.set_head_pose_checked(zero_norm_pose.clone()),
            Err(XrError::MalformedPose(_))
        ));

        let inf_pos_pose = XRPose::from_transform(
            "bad_inf",
            XrTransform {
                position: [f32::INFINITY, 1.6, 0.0],
                orientation: [0.0, 0.0, 0.0, 1.0],
            },
        );
        assert!(matches!(
            host.set_head_pose_checked(inf_pos_pose),
            Err(XrError::MalformedPose(_))
        ));

        // Sanitized setter recovers cleanly to finite unit quaternion
        host.set_head_pose_sanitized(zero_norm_pose);
        assert!(host
            .head_pose()
            .transform
            .orientation
            .iter()
            .all(|c| c.is_finite()));
        assert_approx(host.head_pose().transform.orientation[3], 1.0, 1e-6, "identity w");

        host.begin_session().expect("host model starts session");
        assert!(host.is_session_running());

        // Malformed frame inputs rejected cleanly
        for bad_dt in [f32::NAN, f32::INFINITY, -0.01] {
            assert!(matches!(
                host.wait_and_begin_frame(bad_dt),
                Err(XrError::MalformedFrameInput(_))
            ));
        }

        let timing = host.wait_and_begin_frame(0.011).expect("valid frame step");
        assert_eq!(timing.frame_index, 1);
        assert_eq!(timing.predicted_display_time_ns, 11_000_000);
        assert!(timing.should_render);

        // Pose advancement and display timestamp must stay on the same clock for arbitrary dt_sec
        let mut moving_pose = XRPose::from_transform(
            "moving",
            XrTransform::new([0.0, 1.65, 0.0], [0.0, 0.0, 0.0, 1.0]),
        );
        moving_pose.linear_velocity = [1.0, 0.0, 0.0];
        host.set_head_pose_checked(moving_pose).unwrap();
        let t_before = timing.predicted_display_time_ns;
        let timing_1s = host.wait_and_begin_frame(1.0).expect("1s frame step");
        assert_eq!(timing_1s.frame_index, 2);
        assert_eq!(
            timing_1s.predicted_display_time_ns - t_before,
            1_000_000_000,
            "1.0 s step must advance predicted_display_time_ns by 1_000_000_000 ns"
        );
        assert_approx(host.head_pose().transform.position[0], 1.0, 1e-5, "1 m/s * 1 s");

        // Out-of-range view index and bad clip planes rejected cleanly
        assert_eq!(
            host.locate_view(2, 0.0, 0.1, 100.0, DepthRange::ZeroToOne),
            Err(XrError::ViewIndexOutOfRange {
                view_index: 2,
                view_count: 2,
            })
        );
        assert!(matches!(
            host.locate_view(0, f32::NAN, 0.1, 100.0, DepthRange::ZeroToOne),
            Err(XrError::MalformedFrameInput(_))
        ));
        assert!(matches!(
            host.locate_view(0, 0.0, 10.0, 5.0, DepthRange::ZeroToOne),
            Err(XrError::MalformedFrameInput(_))
        ));

        let left = host
            .locate_view(0, 0.011, 0.1, 100.0, DepthRange::ZeroToOne)
            .expect("left eye locates cleanly");
        assert_eq!(left.eye, XrEye::Left);
        assert!(left
            .view_projection_matrix
            .iter()
            .flatten()
            .all(|v| v.is_finite()));

        // Unbound OpenXR backend never fakes success
        let mut unbound_desktop = UnboundOpenXrBackend::new(crate::HostTarget::LinuxDesktop);
        assert_eq!(
            unbound_desktop.execution_mode(),
            XrBackendExecutionMode::LiveOpenXrRuntime
        );
        assert_eq!(
            unbound_desktop.begin_session(),
            Err(XrError::UnboundOpenXrRuntime)
        );
        assert_eq!(
            unbound_desktop.wait_and_begin_frame(0.011),
            Err(XrError::UnboundOpenXrRuntime)
        );
        assert_eq!(
            unbound_desktop.locate_view(5, 0.0, 0.1, 100.0, DepthRange::ZeroToOne),
            Err(XrError::ViewIndexOutOfRange {
                view_index: 5,
                view_count: 2,
            })
        );
        assert_eq!(
            unbound_desktop.locate_view(0, 0.0, 0.1, 100.0, DepthRange::ZeroToOne),
            Err(XrError::UnboundOpenXrRuntime)
        );

        let mut unbound_web = UnboundOpenXrBackend::new(crate::HostTarget::WebGpuBrowser);
        assert_eq!(
            unbound_web.begin_session(),
            Err(XrError::UnsupportedHost(crate::HostTarget::WebGpuBrowser))
        );
    }

    #[test]
    fn vrs_foveation_mask_adversarial_dimensions_zero_panics_and_bounded() {
        let profile = FoveationProfile {
            level: FoveationLevel::High,
            dynamic: true,
            vertical_offset: f32::NAN,
            gaze_uv: [f32::INFINITY, f32::NEG_INFINITY],
            aspect_gain: [f32::NAN, -5.0],
        };
        let edges: [u32; 5] = [0, 1, 65_536, 1 << 31, u32::MAX];
        for &tx in &edges {
            for &ty in &edges {
                let mask = profile.generate_vrs_mask(tx, ty, Some([f32::NAN, 0.5]));
                assert!(mask.tiles_x >= 1 && mask.tiles_x <= MAX_VRS_TILES_PER_AXIS);
                assert!(mask.tiles_y >= 1 && mask.tiles_y <= MAX_VRS_TILES_PER_AXIS);
                assert_eq!(
                    mask.rates.len(),
                    (mask.tiles_x as usize) * (mask.tiles_y as usize)
                );
                assert!(mask.rates.len() <= MAX_VRS_TILES);
                assert!(mask.focal_uv.iter().all(|v| v.is_finite()));
                assert!(mask.rate_at(0, 0).is_some());
                assert!(mask.rate_at(mask.tiles_x - 1, mask.tiles_y - 1).is_some());
                assert_eq!(mask.rate_at(u32::MAX, u32::MAX), None);
            }
        }

        // Crafted FoveationMask with overflowing dims must not panic in rate_at
        let crafted = FoveationMask {
            tiles_x: u32::MAX,
            tiles_y: u32::MAX,
            focal_uv: [0.5, 0.5],
            rates: vec![ShadingRate::Rate1x1],
        };
        assert_eq!(crafted.rate_at(u32::MAX - 1, u32::MAX - 1), None);
    }

    #[test]
    #[ignore]
    fn bench_w14b_platform() {
        use crate::KeyCode;
        use std::collections::BTreeSet;
        use std::hint::black_box;
        use std::time::Instant;

        // Faithful BEFORE baseline reproducing pre-fix InputServer + XRServer::sync_inputs_to_server
        #[derive(Clone, Copy, Default)]
        struct LegacyActionState {
            strength: f32,
            is_pressed: bool,
            just_pressed: bool,
            just_released: bool,
        }

        struct LegacyInputServer {
            actions: BTreeMap<String, (f32, Vec<InputTrigger>)>,
            action_states: BTreeMap<String, LegacyActionState>,
            pressed_keys: BTreeSet<KeyCode>,
            pressed_mouse_buttons: BTreeSet<crate::MouseButtonId>,
            gamepad_buttons: BTreeMap<(u32, GamepadButtonId), f32>,
            gamepad_axes: BTreeMap<(u32, GamepadAxisId), f32>,
            ctrl_down: bool,
            shift_down: bool,
            alt_down: bool,
            meta_down: bool,
        }

        impl LegacyInputServer {
            fn from_map(map: &InputMap, action_names: &[String]) -> Self {
                let mut actions = BTreeMap::new();
                for name in action_names {
                    actions.insert(
                        name.clone(),
                        (
                            map.action_get_deadzone(name),
                            map.triggers_for(name).to_vec(),
                        ),
                    );
                }
                let mut s = Self {
                    actions,
                    action_states: BTreeMap::new(),
                    pressed_keys: BTreeSet::new(),
                    pressed_mouse_buttons: BTreeSet::new(),
                    gamepad_buttons: BTreeMap::new(),
                    gamepad_axes: BTreeMap::new(),
                    ctrl_down: false,
                    shift_down: false,
                    alt_down: false,
                    meta_down: false,
                };
                s.recalculate_all_actions();
                s
            }

            fn begin_frame(&mut self) {
                for state in self.action_states.values_mut() {
                    state.just_pressed = false;
                    state.just_released = false;
                }
            }

            fn feed_event(&mut self, event: InputEvent) {
                match event {
                    InputEvent::Key {
                        key,
                        pressed,
                        ctrl,
                        shift,
                        alt,
                        meta,
                    } => {
                        self.ctrl_down = ctrl;
                        self.shift_down = shift;
                        self.alt_down = alt;
                        self.meta_down = meta;
                        if pressed {
                            self.pressed_keys.insert(key);
                        } else {
                            self.pressed_keys.remove(&key);
                        }
                    }
                    InputEvent::MouseButton { button, pressed } => {
                        if pressed {
                            self.pressed_mouse_buttons.insert(button);
                        } else {
                            self.pressed_mouse_buttons.remove(&button);
                        }
                    }
                    InputEvent::MouseMotion { .. } => {}
                    InputEvent::GamepadButton {
                        pad,
                        button,
                        pressed,
                        strength,
                    } => {
                        let st = if pressed {
                            if strength > 0.0 {
                                strength.clamp(0.0, 1.0)
                            } else {
                                1.0
                            }
                        } else {
                            0.0
                        };
                        self.gamepad_buttons.insert((pad, button), st);
                    }
                    InputEvent::GamepadAxis { pad, axis, value } => {
                        self.gamepad_axes
                            .insert((pad, axis), value.clamp(-1.0, 1.0));
                    }
                }
                self.recalculate_all_actions();
            }

            fn recalculate_all_actions(&mut self) {
                for (action_name, (deadzone, triggers)) in &self.actions {
                    let mut max_strength = 0.0_f32;
                    for trigger in triggers {
                        let s = self.eval_trigger(trigger);
                        if s > max_strength {
                            max_strength = s;
                        }
                    }
                    let effective = if max_strength >= *deadzone {
                        max_strength
                    } else {
                        0.0
                    };
                    let now_pressed = effective > 0.0;
                    let entry = self.action_states.entry(action_name.clone()).or_default();
                    if now_pressed && !entry.is_pressed {
                        entry.just_pressed = true;
                    } else if !now_pressed && entry.is_pressed {
                        entry.just_released = true;
                    }
                    entry.is_pressed = now_pressed;
                    entry.strength = effective;
                }
            }

            fn eval_trigger(&self, trigger: &InputTrigger) -> f32 {
                match trigger {
                    InputTrigger::Key {
                        key,
                        ctrl,
                        shift,
                        alt,
                        meta,
                    } => {
                        if !self.pressed_keys.contains(key) {
                            return 0.0;
                        }
                        if (*ctrl && !self.ctrl_down)
                            || (*shift && !self.shift_down)
                            || (*alt && !self.alt_down)
                            || (*meta && !self.meta_down)
                        {
                            return 0.0;
                        }
                        1.0
                    }
                    InputTrigger::MouseButton(b) => {
                        if self.pressed_mouse_buttons.contains(b) {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    InputTrigger::GamepadButton { pad, button } => {
                        if let Some(p) = pad {
                            self.gamepad_buttons
                                .get(&(*p, *button))
                                .copied()
                                .unwrap_or(0.0)
                        } else {
                            let mut max_s = 0.0_f32;
                            for ((_, b), &s) in &self.gamepad_buttons {
                                if b == button && s > max_s {
                                    max_s = s;
                                }
                            }
                            max_s
                        }
                    }
                    InputTrigger::GamepadAxis {
                        pad,
                        axis,
                        direction,
                    } => {
                        let dir_sign = if *direction >= 0.0 { 1.0 } else { -1.0 };
                        let val = if let Some(p) = pad {
                            self.gamepad_axes.get(&(*p, *axis)).copied().unwrap_or(0.0)
                        } else {
                            let mut max_v = 0.0_f32;
                            for ((_, a), &v) in &self.gamepad_axes {
                                if a == axis {
                                    let proj = v * dir_sign;
                                    if proj > max_v {
                                        max_v = proj;
                                    }
                                }
                            }
                            max_v * dir_sign
                        };
                        let defl = val * dir_sign;
                        if defl > 0.0 { defl.clamp(0.0, 1.0) } else { 0.0 }
                    }
                }
            }

            fn strength(&self, action: &str) -> f32 {
                self.action_states.get(action).map_or(0.0, |s| s.strength)
            }
        }

        fn legacy_sync_xr(
            xr: &XRServer,
            legacy_states: &BTreeMap<(String, String, Option<XrHandSide>), XrActionValue>,
            server: &mut LegacyInputServer,
        ) {
            let mut profiles_to_apply: Vec<&XrInteractionProfile> = Vec::new();
            for active_path in xr.active_hand_profiles.iter().flatten() {
                if let Some(p) = xr.interaction_profiles.get(active_path)
                    && !profiles_to_apply
                        .iter()
                        .any(|x| x.profile_path == p.profile_path)
                {
                    profiles_to_apply.push(p);
                }
            }
            if profiles_to_apply.is_empty() {
                profiles_to_apply.extend(xr.interaction_profiles.values());
            }
            for profile in profiles_to_apply {
                for binding in &profile.bindings {
                    let Some(set) = xr.action_sets.get(&binding.action_set) else {
                        continue;
                    };
                    if !set.enabled {
                        continue;
                    }
                    let val = legacy_states
                        .get(&(
                            binding.action_set.clone(),
                            binding.action_name.clone(),
                            binding.hand,
                        ))
                        .or_else(|| {
                            legacy_states.get(&(
                                binding.action_set.clone(),
                                binding.action_name.clone(),
                                None,
                            ))
                        });
                    let Some(val) = val else {
                        continue;
                    };
                    let pad = binding.hand.map_or(XR_PAD_LEFT, XrHandSide::default_pad_id);
                    let dz = set
                        .actions
                        .get(&binding.action_name)
                        .map_or(0.0, |a| a.deadzone);
                    match val {
                        XrActionValue::Bool(pressed) => {
                            let pressed = *pressed;
                            for trig in &binding.input_triggers {
                                if let InputTrigger::GamepadButton { button, .. } = trig {
                                    server.feed_event(InputEvent::GamepadButton {
                                        pad,
                                        button: *button,
                                        pressed,
                                        strength: if pressed { 1.0 } else { 0.0 },
                                    });
                                }
                            }
                        }
                        XrActionValue::Float(strength) => {
                            let clean = if strength.is_finite() {
                                strength.clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let pressed = clean >= dz && clean > 0.0;
                            for trig in &binding.input_triggers {
                                if let InputTrigger::GamepadButton { button, .. } = trig {
                                    server.feed_event(InputEvent::GamepadButton {
                                        pad,
                                        button: *button,
                                        pressed,
                                        strength: clean,
                                    });
                                }
                            }
                        }
                        XrActionValue::Vector2(xy) => {
                            let (ax, ay) = match binding.hand {
                                Some(XrHandSide::Right) => {
                                    (GamepadAxisId::RightStickX, GamepadAxisId::RightStickY)
                                }
                                _ => (GamepadAxisId::LeftStickX, GamepadAxisId::LeftStickY),
                            };
                            server.feed_event(InputEvent::GamepadAxis {
                                pad,
                                axis: ax,
                                value: xy[0].clamp(-1.0, 1.0),
                            });
                            server.feed_event(InputEvent::GamepadAxis {
                                pad,
                                axis: ay,
                                value: xy[1].clamp(-1.0, 1.0),
                            });
                        }
                        XrActionValue::Pose(_) => {}
                    }
                }
            }
        }

        // Setup: 40 actions, 30 XR bindings, 1,000 MouseMotion/frame x 120 frames
        const FRAMES: usize = 120;
        const MOUSE_EVENTS_PER_FRAME: usize = 1_000;
        const NUM_XR_BINDINGS: usize = 30;
        const NUM_ACTIONS: usize = 40;

        let buttons = [
            GamepadButtonId::South,
            GamepadButtonId::East,
            GamepadButtonId::North,
            GamepadButtonId::West,
            GamepadButtonId::LeftTrigger,
            GamepadButtonId::LeftTrigger2,
            GamepadButtonId::RightTrigger,
            GamepadButtonId::RightTrigger2,
            GamepadButtonId::Select,
            GamepadButtonId::Start,
            GamepadButtonId::LeftThumb,
            GamepadButtonId::RightThumb,
            GamepadButtonId::DPadUp,
            GamepadButtonId::DPadDown,
            GamepadButtonId::DPadLeft,
        ];

        let mut xr = XRServer::new();
        let mut gameplay = XrActionSet::new("gameplay", 1);
        let mut profile = XrInteractionProfile::new("/interaction_profiles/foreplay/bench_30");
        let mut xr_binding_names: Vec<String> = Vec::with_capacity(NUM_XR_BINDINGS);
        let mut action_names: Vec<String> = Vec::with_capacity(NUM_ACTIONS);

        for i in 0..NUM_XR_BINDINGS {
            let name = format!("xr_action_{i:02}");
            let hand = if i % 2 == 0 {
                XrHandSide::Left
            } else {
                XrHandSide::Right
            };
            let btn = buttons[i % buttons.len()];
            let pad = Some(hand.default_pad_id());
            if i == 0 || i == 1 {
                let axis_names = [
                    format!("{name}_neg_x"),
                    format!("{name}_pos_x"),
                    format!("{name}_neg_y"),
                    format!("{name}_pos_y"),
                ];
                gameplay.add_action(XrActionSpec::new(&name, XrActionType::Vector2).with_deadzone(0.15));
                profile.bind_vector2_path(
                    "gameplay",
                    &name,
                    format!(
                        "/user/hand/{}/input/thumbstick",
                        if i == 0 { "left" } else { "right" }
                    ),
                    axis_names.clone(),
                );
                action_names.extend(axis_names);
            } else if i % 3 == 0 {
                gameplay.add_action(XrActionSpec::new(&name, XrActionType::Float).with_deadzone(0.1));
                profile.bindings.push(XrBindingEntry {
                    action_set: "gameplay".to_string(),
                    action_name: name.clone(),
                    openxr_path: format!("/user/hand/left/input/trig_{i}"),
                    hand: Some(hand),
                    input_triggers: vec![InputTrigger::gamepad_button(pad, btn)],
                    vector_axis_actions: None,
                });
            } else {
                gameplay.add_action(XrActionSpec::new(&name, XrActionType::Bool));
                profile.bindings.push(XrBindingEntry {
                    action_set: "gameplay".to_string(),
                    action_name: name.clone(),
                    openxr_path: format!("/user/hand/right/input/btn_{i}"),
                    hand: Some(hand),
                    input_triggers: vec![InputTrigger::gamepad_button(pad, btn)],
                    vector_axis_actions: None,
                });
            }
            xr_binding_names.push(name.clone());
            action_names.push(name);
        }

        xr.register_action_set(gameplay);
        let profile_path = profile.profile_path.clone();
        xr.register_interaction_profile(profile);
        xr.activate_interaction_profile(XrHandSide::Left, profile_path.clone());
        xr.activate_interaction_profile(XrHandSide::Right, profile_path);

        let mut map = InputMap::new();
        xr.sync_actions_to_input_map(&mut map);
        let extra_keys = [
            KeyCode::KeyW,
            KeyCode::KeyA,
            KeyCode::KeyS,
            KeyCode::KeyD,
            KeyCode::Space,
            KeyCode::ShiftLeft,
            KeyCode::ControlLeft,
            KeyCode::KeyE,
            KeyCode::KeyR,
            KeyCode::KeyF,
        ];
        let mut extra_idx = 0usize;
        while action_names.len() < NUM_ACTIONS {
            let name = format!("kb_action_{extra_idx:02}");
            map.add_action(&name, 0.5);
            map.action_add_trigger(
                &name,
                InputTrigger::key(extra_keys[extra_idx % extra_keys.len()]),
            );
            action_names.push(name);
            extra_idx += 1;
        }
        assert_eq!(action_names.len(), NUM_ACTIONS);

        // Pre-register initial states on both XRServer and legacy mirror
        let mut legacy_states: BTreeMap<(String, String, Option<XrHandSide>), XrActionValue> =
            BTreeMap::new();
        for (i, name) in xr_binding_names.iter().enumerate() {
            let hand = Some(if i % 2 == 0 {
                XrHandSide::Left
            } else {
                XrHandSide::Right
            });
            let init_val = if i == 0 || i == 1 {
                XrActionValue::Vector2([0.0, 0.0])
            } else if i % 3 == 0 {
                XrActionValue::Float(0.0)
            } else {
                XrActionValue::Bool(false)
            };
            xr.set_action_value("gameplay", name, hand, init_val.clone())
                .unwrap();
            legacy_states.insert(("gameplay".to_string(), name.clone(), hand), init_val);
        }

        // Benchmark BEFORE
        let mut legacy_server = LegacyInputServer::from_map(&map, &action_names);
        let mut before_checksum = 0.0_f64;
        let t_before = Instant::now();
        for frame in 0..FRAMES {
            legacy_server.begin_frame();
            for m in 0..MOUSE_EVENTS_PER_FRAME {
                let d = black_box(((frame + m) & 7) as f32 * 0.25);
                legacy_server.feed_event(InputEvent::MouseMotion {
                    delta: [d, -d],
                    position: [640.0 + d, 360.0 - d],
                });
            }
            // Mutate dynamic XR inputs every frame
            let stick_x = ((frame as f32) * 0.13).sin();
            let stick_y = ((frame as f32) * 0.17).cos();
            let trig = ((frame % 20) as f32) / 20.0;
            let pressed = (frame & 1) == 0;
            legacy_states.insert(
                ("gameplay".to_string(), xr_binding_names[0].clone(), Some(XrHandSide::Left)),
                XrActionValue::Vector2([stick_x, stick_y]),
            );
            legacy_states.insert(
                ("gameplay".to_string(), xr_binding_names[3].clone(), Some(XrHandSide::Right)),
                XrActionValue::Float(trig),
            );
            legacy_states.insert(
                ("gameplay".to_string(), xr_binding_names[4].clone(), Some(XrHandSide::Left)),
                XrActionValue::Bool(pressed),
            );
            legacy_sync_xr(&xr, &legacy_states, &mut legacy_server);
            for name in &action_names {
                before_checksum += f64::from(black_box(legacy_server.strength(name)));
            }
        }
        let before_ns = t_before.elapsed().as_nanos() as f64;
        let before_ns_per_frame = before_ns / (FRAMES as f64);

        // Benchmark AFTER
        let mut fast_server = InputServer::new(map);
        let interned_ids: Vec<_> = action_names
            .iter()
            .map(|n| fast_server.resolve_action(n).expect("interned"))
            .collect();
        let mut after_checksum = 0.0_f64;
        let t_after = Instant::now();
        for frame in 0..FRAMES {
            fast_server.begin_frame();
            for m in 0..MOUSE_EVENTS_PER_FRAME {
                let d = black_box(((frame + m) & 7) as f32 * 0.25);
                fast_server.feed_event(InputEvent::MouseMotion {
                    delta: [d, -d],
                    position: [640.0 + d, 360.0 - d],
                });
            }
            let stick_x = ((frame as f32) * 0.13).sin();
            let stick_y = ((frame as f32) * 0.17).cos();
            let trig = ((frame % 20) as f32) / 20.0;
            let pressed = (frame & 1) == 0;
            xr.set_action_value_borrowed(
                "gameplay",
                &xr_binding_names[0],
                Some(XrHandSide::Left),
                XrActionValue::Vector2([stick_x, stick_y]),
            )
            .unwrap();
            xr.set_action_value_borrowed(
                "gameplay",
                &xr_binding_names[3],
                Some(XrHandSide::Right),
                XrActionValue::Float(trig),
            )
            .unwrap();
            xr.set_action_value_borrowed(
                "gameplay",
                &xr_binding_names[4],
                Some(XrHandSide::Left),
                XrActionValue::Bool(pressed),
            )
            .unwrap();
            xr.sync_inputs_to_server(&mut fast_server);
            for &id in &interned_ids {
                after_checksum += f64::from(black_box(fast_server.get_action_id_strength(id)));
            }
        }
        let after_ns = t_after.elapsed().as_nanos() as f64;
        let after_ns_per_frame = after_ns / (FRAMES as f64);
        let speedup = before_ns_per_frame / after_ns_per_frame.max(1.0);

        assert!(
            (before_checksum - after_checksum).abs() < 1e-3,
            "BEFORE ({before_checksum}) and AFTER ({after_checksum}) action checksums diverged"
        );
        assert!(after_checksum > 10.0, "benchmark checksum must reflect live dynamic input");

        println!(
            "bench_w14b_platform (1000 MouseMotion + 30 XR bindings x 40 actions x 120 frames):\n  BEFORE: {before_ns_per_frame:.1} ns/frame ({:.2} ms total)\n  AFTER:  {after_ns_per_frame:.1} ns/frame ({:.3} ms total)\n  SPEEDUP: {speedup:.2}x (checksum={after_checksum:.3})",
            before_ns / 1e6,
            after_ns / 1e6,
        );
    }
}
