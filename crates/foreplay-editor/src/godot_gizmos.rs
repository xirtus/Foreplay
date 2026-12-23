//! Godot 4 Spatial Gizmos, Curve3D Handles & Theme/Resource Inspector Previews (`foreplay-editor`).
//!
//! Clean-room `GPL-3.0-only` editor tooling that strictly dispatches every scene mutation
//! through [`foreplay_ir::EditorCommand`] (never mutating `IrScene` directly):
//! - **CSG Brush Boolean Mode (`Union`, `Intersection`, `Subtraction`)** with color-coded 3D
//!   wireframe overlays (`CSGBox3D`, `CSGSphere3D`, `CSGCylinder3D`, `CSGTorus3D`, etc.).
//! - **`Curve3D` / `Path3D` Bezier Control-Point & Tangent Handle Gizmo** backed directly by
//!   [`foreplay_ir::curves_noise::Curve3D`] (including Bishop parallel-transport frames and
//!   `PathFollow3D` preview evaluation).
//! - **`DirectionalLight3D` / `OmniLight3D` / `SpotLight3D` / `ReflectionProbe` / `VoxelGI` /
//!   `Decal` / `FogVolume` Wireframe Frustum & Box Gizmos** with interactive range/extent handles.
//! - **Shader & Theme Live Inspector Widgets**: 12-mode `Tween` ease curve previewer,
//!   [`foreplay_ir::curves_noise::FastNoiseLite`] + [`Gradient1D`] live texture previewer,
//!   and `StyleBoxFlat` interactive card previewer.

use std::f32::consts::{PI, TAU};

use bevy_math::{Quat, Vec3};
use egui::{
    Align2, Color32, ColorImage, CornerRadius, DragValue, FontId, PointerButton, Pos2, Rect,
    RichText, Sense, Stroke, TextureOptions, Ui, Vec2,
};
use foreplay_ir::curves_noise::{
    Curve3D, FastNoiseLite, FractalType, Gradient1D, GradientStop, NoiseTextureGenerator, NoiseType,
};
use foreplay_ir::{EditorCommand, IrNode, IrValue, NodeId};

use crate::ForeplayEditorApp;
use crate::camera::Camera3D;
use crate::theme::{
    CHROMA_AMBER_AUDIO, CHROMA_CORAL_3D, CHROMA_CYAN_2D, CHROMA_EMERALD_THREEJS,
    CHROMA_VIOLET_ANIM, COLOR_ACCENT_BLUE, COLOR_AXIS_X, COLOR_AXIS_Y, COLOR_AXIS_Z, COLOR_BG_DARK,
    COLOR_BORDER, COLOR_SUCCESS_GREEN, COLOR_TEXT_MUTED, COLOR_TEXT_NORMAL, COLOR_WARN_YELLOW,
};

pub const CURVE_POINTS_KEY: &str = "curve_points";
pub const CURVE_IN_TANGENTS_KEY: &str = "curve_in_tangents";
pub const CURVE_OUT_TANGENTS_KEY: &str = "curve_out_tangents";
pub const CURVE_TILTS_KEY: &str = "curve_tilts";
pub const CURVE_CLOSED_KEY: &str = "closed";
pub const CURVE_BAKE_INTERVAL_KEY: &str = "bake_interval";

/// Godot `CSGShape3D::Operation` boolean mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CsgBooleanOp {
    Union = 0,
    Intersection = 1,
    Subtraction = 2,
}

impl CsgBooleanOp {
    pub const ALL: [Self; 3] = [Self::Union, Self::Intersection, Self::Subtraction];

    /// Converts from Godot `operation` integer (`0=Union`, `1=Intersection`, `2=Subtraction`).
    #[must_use]
    pub const fn from_godot_i64(val: i64) -> Self {
        match val {
            1 => Self::Intersection,
            2 => Self::Subtraction,
            _ => Self::Union,
        }
    }

    #[must_use]
    pub const fn as_godot_i64(self) -> i64 {
        self as i64
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Union => "Union",
            Self::Intersection => "Intersect",
            Self::Subtraction => "Subtract",
        }
    }

    #[must_use]
    pub const fn badge(self) -> &'static str {
        match self {
            Self::Union => "∪ UNION",
            Self::Intersection => "∩ INT",
            Self::Subtraction => "− SUB",
        }
    }

    #[must_use]
    pub const fn gizmo_color(self) -> Color32 {
        match self {
            Self::Union => CHROMA_EMERALD_THREEJS,
            Self::Intersection => CHROMA_CYAN_2D,
            Self::Subtraction => CHROMA_CORAL_3D,
        }
    }
}

/// Which handle on a `Curve3D` Bezier control point is targeted in the 3D viewport.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum CurveHandleKind {
    #[default]
    Position,
    InTangent,
    OutTangent,
}

/// Interactive state for editing `Curve3D` / `Path3D` splines in 3D Viewport and Inspector.
#[derive(Clone, PartialEq, Debug)]
pub struct Curve3DGizmoState {
    pub selected_point: Option<usize>,
    pub active_handle: CurveHandleKind,
    pub show_tangent_arms: bool,
    pub show_bishop_frames: bool,
    pub preview_progress_ratio: f32,
}

impl Default for Curve3DGizmoState {
    fn default() -> Self {
        Self {
            selected_point: Some(0),
            active_handle: CurveHandleKind::Position,
            show_tangent_arms: true,
            show_bishop_frames: true,
            preview_progress_ratio: 0.25,
        }
    }
}

/// Classification of special Godot 3D spatial helper gizmos.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum GodotSpatialGizmoKind {
    DirectionalLight3D,
    OmniLight3D,
    SpotLight3D,
    ReflectionProbe,
    VoxelGI,
    Decal,
    FogVolume,
}

/// All 12 Godot `Tween::TransitionType` presets for live curve previewing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum TweenTransitionPreset {
    #[default]
    Linear,
    Sine,
    Quint,
    Quart,
    Quad,
    Expo,
    Elastic,
    Cubic,
    Circ,
    Bounce,
    Back,
    Spring,
}

impl TweenTransitionPreset {
    pub const ALL: [Self; 12] = [
        Self::Linear,
        Self::Sine,
        Self::Quint,
        Self::Quart,
        Self::Quad,
        Self::Expo,
        Self::Elastic,
        Self::Cubic,
        Self::Circ,
        Self::Bounce,
        Self::Back,
        Self::Spring,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Sine => "Sine",
            Self::Quint => "Quint",
            Self::Quart => "Quart",
            Self::Quad => "Quad",
            Self::Expo => "Expo",
            Self::Elastic => "Elastic",
            Self::Cubic => "Cubic",
            Self::Circ => "Circ",
            Self::Bounce => "Bounce",
            Self::Back => "Back",
            Self::Spring => "Spring",
        }
    }
}

/// All 4 Godot `Tween::EaseType` curve shaping modes.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, Hash)]
pub enum TweenEasePreset {
    #[default]
    In,
    Out,
    InOut,
    OutIn,
}

impl TweenEasePreset {
    pub const ALL: [Self; 4] = [Self::In, Self::Out, Self::InOut, Self::OutIn];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::In => "Ease In",
            Self::Out => "Ease Out",
            Self::InOut => "Ease InOut",
            Self::OutIn => "Ease OutIn",
        }
    }
}

/// Interactive preview parameters for `StyleBoxFlat` UI theme styling.
#[derive(Clone, PartialEq, Debug)]
pub struct StyleBoxFlatPreview {
    pub bg_color: [f32; 4],
    pub border_color: [f32; 4],
    pub border_width: f32,
    pub corner_radius: f32,
    pub shadow_size: f32,
    pub shadow_color: [f32; 4],
    pub preview_text: String,
}

impl Default for StyleBoxFlatPreview {
    fn default() -> Self {
        Self {
            bg_color: [0.14, 0.17, 0.24, 0.96],
            border_color: [0.37, 0.51, 1.0, 0.95],
            border_width: 2.0,
            corner_radius: 8.0,
            shadow_size: 4.0,
            shadow_color: [0.0, 0.0, 0.0, 0.45],
            preview_text: "StyleBoxFlat Live Preview".into(),
        }
    }
}

/// State backing `Tween`, `FastNoiseLite`, `Gradient1D`, and `StyleBoxFlat` inspector widgets.
#[derive(Clone, PartialEq, Debug)]
pub struct InspectorPreviewState {
    pub tween_transition: TweenTransitionPreset,
    pub tween_ease: TweenEasePreset,
    pub tween_playhead: f32,
    pub tween_playing: bool,
    pub noise: FastNoiseLite,
    pub noise_tint_ramp: Gradient1D,
    pub noise_preview_size: usize,
    cached_noise_hash: u64,
    cached_noise_rgba: Vec<u8>,
    pub stylebox: StyleBoxFlatPreview,
}

impl Default for InspectorPreviewState {
    fn default() -> Self {
        let ramp = Gradient1D::from_stops(vec![
            GradientStop::new(0.0, [0.07, 0.09, 0.15, 1.0]),
            GradientStop::new(0.45, [0.20, 0.48, 0.78, 1.0]),
            GradientStop::new(0.85, [0.76, 0.89, 0.96, 1.0]),
            GradientStop::new(1.0, [1.0, 1.0, 1.0, 1.0]),
        ]);
        let mut s = Self {
            tween_transition: TweenTransitionPreset::Cubic,
            tween_ease: TweenEasePreset::InOut,
            tween_playhead: 0.35,
            tween_playing: false,
            noise: FastNoiseLite::default(),
            noise_tint_ramp: ramp,
            noise_preview_size: 64,
            cached_noise_hash: 0,
            cached_noise_rgba: Vec::new(),
            stylebox: StyleBoxFlatPreview::default(),
        };
        s.refresh_noise_preview();
        s
    }
}

impl InspectorPreviewState {
    /// Ensures cached RGBA buffer matches the current `FastNoiseLite` + `Gradient1D` parameters.
    pub fn refresh_noise_preview(&mut self) -> &[u8] {
        let hash = self.compute_noise_hash();
        let expected_len = self.noise_preview_size.max(8).pow(2) * 4;
        if hash != self.cached_noise_hash || self.cached_noise_rgba.len() != expected_len {
            let size = self.noise_preview_size.clamp(8, 128);
            let noise_gen = NoiseTextureGenerator {
                noise: self.noise.clone(),
                seamless: true,
                seamless_torus_radius: 2.0,
                bump_strength: 6.0,
                invert: false,
            };
            let heights = noise_gen.generate_heightmap_f32(size, size);
            let mut rgba = Vec::with_capacity(heights.len() * 4);
            for h in heights {
                let c = self.noise_tint_ramp.sample(h);
                rgba.push((c[0].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgba.push((c[1].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgba.push((c[2].clamp(0.0, 1.0) * 255.0).round() as u8);
                rgba.push(255);
            }
            self.cached_noise_rgba = rgba;
            self.cached_noise_hash = hash;
        }
        &self.cached_noise_rgba
    }

    fn compute_noise_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        let mix = |acc: &mut u64, val: u64| {
            *acc ^= val;
            *acc = acc.wrapping_mul(0x0100_0000_01b3);
        };
        mix(&mut h, self.noise.seed as u64);
        mix(&mut h, u64::from(self.noise.frequency.to_bits()));
        mix(&mut h, self.noise.noise_type as u64);
        mix(&mut h, self.noise.fractal_type as u64);
        mix(&mut h, u64::from(self.noise.fractal_octaves));
        mix(&mut h, u64::from(self.noise.domain_warp_enabled));
        mix(&mut h, self.noise_preview_size as u64);
        for stop in self.noise_tint_ramp.stops() {
            mix(&mut h, u64::from(stop.offset.to_bits()));
            for ch in stop.color {
                mix(&mut h, u64::from(ch.to_bits()));
            }
        }
        h
    }
}

/// Top-level Godot viewport gizmo & inspector widget state embedded on `ForeplayEditorApp`.
#[derive(Clone, PartialEq, Debug)]
pub struct GodotGizmosState {
    pub enabled: bool,
    pub show_frustums_and_volumes: bool,
    pub curve_editor: Curve3DGizmoState,
    pub previews: InspectorPreviewState,
}

impl Default for GodotGizmosState {
    fn default() -> Self {
        Self {
            enabled: true,
            show_frustums_and_volumes: true,
            curve_editor: Curve3DGizmoState::default(),
            previews: InspectorPreviewState::default(),
        }
    }
}

// =========================================================================
// Pure Geometry & EditorCommand Helpers
// =========================================================================

/// Returns `true` if `node` is any Godot CSG brush (`CSGBox3D`, `CSGSphere3D`, etc.).
#[must_use]
pub fn is_csg_node(node: &IrNode) -> bool {
    node.class_name.starts_with("CSG")
}

/// Reads CSG boolean operation from `node.properties["operation"]` (defaults to `Union`).
#[must_use]
pub fn read_csg_operation(node: &IrNode) -> CsgBooleanOp {
    match node.properties.get("operation") {
        Some(IrValue::I64(op)) => CsgBooleanOp::from_godot_i64(*op),
        _ => CsgBooleanOp::Union,
    }
}

/// Builds an invertible [`EditorCommand::SetProperty`] switching CSG boolean operation.
#[must_use]
pub fn set_csg_operation_command(node: &IrNode, op: CsgBooleanOp) -> EditorCommand {
    EditorCommand::SetProperty {
        node_id: node.id,
        key: "operation".into(),
        old_value: node.properties.get("operation").cloned(),
        new_value: Some(IrValue::I64(op.as_godot_i64())),
    }
}

/// Builds an invertible [`EditorCommand::SetProperty`] toggling CSG `use_collision`.
#[must_use]
pub fn set_csg_use_collision_command(node: &IrNode, enabled: bool) -> EditorCommand {
    EditorCommand::SetProperty {
        node_id: node.id,
        key: "use_collision".into(),
        old_value: node.properties.get("use_collision").cloned(),
        new_value: Some(IrValue::Bool(enabled)),
    }
}

/// Returns `true` if `node` represents a `Path3D` or carries serialized `Curve3D` data.
#[must_use]
pub fn is_path3d_node(node: &IrNode) -> bool {
    node.class_name == "Path3D" || node.properties.contains_key(CURVE_POINTS_KEY)
}

/// Classifies Godot 3D spatial gizmos (`Light3D`, `ReflectionProbe`, `VoxelGI`, `Decal`, `FogVolume`).
#[must_use]
pub fn classify_spatial_gizmo(node: &IrNode) -> Option<GodotSpatialGizmoKind> {
    match node.class_name.as_str() {
        "DirectionalLight3D" => Some(GodotSpatialGizmoKind::DirectionalLight3D),
        "OmniLight3D" => Some(GodotSpatialGizmoKind::OmniLight3D),
        "SpotLight3D" => Some(GodotSpatialGizmoKind::SpotLight3D),
        "ReflectionProbe" => Some(GodotSpatialGizmoKind::ReflectionProbe),
        "VoxelGI" => Some(GodotSpatialGizmoKind::VoxelGI),
        "Decal" => Some(GodotSpatialGizmoKind::Decal),
        "FogVolume" => Some(GodotSpatialGizmoKind::FogVolume),
        _ => None,
    }
}

/// Extracts [`Curve3D`] control points, tangents, tilts, and flags from an `IrNode`.
/// If no curve points have been authored yet, returns a canonical 3-point starter Bezier arc.
#[must_use]
pub fn read_curve3d_from_node(node: &IrNode) -> Curve3D {
    let mut curve = Curve3D::new();
    if let Some(IrValue::F64(interval)) = node.properties.get(CURVE_BAKE_INTERVAL_KEY) {
        curve.bake_interval = (*interval as f32).clamp(0.05, 10.0);
    }
    if let Some(IrValue::Bool(closed)) = node.properties.get(CURVE_CLOSED_KEY) {
        curve.closed = *closed;
    }

    let pts = read_vec3_array(node.properties.get(CURVE_POINTS_KEY));
    if pts.is_empty() {
        curve.add_point([-3.0, 0.5, 0.0], [0.0, 0.0, 0.0], [1.2, 0.8, 0.5], 0.0);
        curve.add_point([0.0, 1.8, 1.5], [-1.0, 0.0, -0.5], [1.0, 0.0, 0.5], 0.15);
        curve.add_point([3.0, 0.5, 0.0], [-1.2, 0.8, -0.5], [0.0, 0.0, 0.0], 0.0);
        return curve;
    }

    let ins = read_vec3_array(node.properties.get(CURVE_IN_TANGENTS_KEY));
    let outs = read_vec3_array(node.properties.get(CURVE_OUT_TANGENTS_KEY));
    let tilts = read_f64_array(node.properties.get(CURVE_TILTS_KEY));
    for (idx, &pos) in pts.iter().enumerate() {
        let in_t = ins.get(idx).copied().unwrap_or([0.0, 0.0, 0.0]);
        let out_t = outs.get(idx).copied().unwrap_or([0.0, 0.0, 0.0]);
        let tilt = tilts.get(idx).copied().unwrap_or(0.0) as f32;
        curve.add_point(pos, in_t, out_t, tilt);
    }
    curve
}

/// Encodes a modified [`Curve3D`] into an invertible [`EditorCommand::Batch`].
#[must_use]
pub fn build_curve3d_sync_command(
    node: &IrNode,
    curve: &Curve3D,
    label: impl Into<String>,
) -> EditorCommand {
    let points = IrValue::Array(
        curve
            .points()
            .iter()
            .map(|p| IrValue::Vec3(p.position))
            .collect(),
    );
    let in_tangents = IrValue::Array(
        curve
            .points()
            .iter()
            .map(|p| IrValue::Vec3(p.in_ctrl))
            .collect(),
    );
    let out_tangents = IrValue::Array(
        curve
            .points()
            .iter()
            .map(|p| IrValue::Vec3(p.out_ctrl))
            .collect(),
    );
    let tilts = IrValue::Array(
        curve
            .points()
            .iter()
            .map(|p| IrValue::F64(f64::from(p.tilt)))
            .collect(),
    );

    let pairs = [
        (CURVE_POINTS_KEY, points),
        (CURVE_IN_TANGENTS_KEY, in_tangents),
        (CURVE_OUT_TANGENTS_KEY, out_tangents),
        (CURVE_TILTS_KEY, tilts),
        (CURVE_CLOSED_KEY, IrValue::Bool(curve.closed)),
        (
            CURVE_BAKE_INTERVAL_KEY,
            IrValue::F64(f64::from(curve.bake_interval)),
        ),
    ];

    let commands = pairs
        .into_iter()
        .map(|(key, val)| EditorCommand::SetProperty {
            node_id: node.id,
            key: key.to_owned(),
            old_value: node.properties.get(key).cloned(),
            new_value: Some(val),
        })
        .collect();

    EditorCommand::Batch {
        label: label.into(),
        commands,
    }
}

/// Generates an [`EditorCommand`] moving a `Curve3D` control point or tangent handle in local space.
#[must_use]
pub fn move_curve3d_handle_command(
    node: &IrNode,
    point_idx: usize,
    handle: CurveHandleKind,
    new_local_pos: [f32; 3],
) -> Option<EditorCommand> {
    let curve = read_curve3d_from_node(node);
    let pts = curve.points();
    if point_idx >= pts.len() {
        return None;
    }
    let mut rebuilt = Curve3D::new();
    rebuilt.closed = curve.closed;
    rebuilt.bake_interval = curve.bake_interval;

    for (idx, p) in pts.iter().enumerate() {
        if idx == point_idx {
            match handle {
                CurveHandleKind::Position => {
                    rebuilt.add_point(new_local_pos, p.in_ctrl, p.out_ctrl, p.tilt);
                }
                CurveHandleKind::InTangent => {
                    rebuilt.add_point(p.position, new_local_pos, p.out_ctrl, p.tilt);
                }
                CurveHandleKind::OutTangent => {
                    rebuilt.add_point(p.position, p.in_ctrl, new_local_pos, p.tilt);
                }
            }
        } else {
            rebuilt.add_point(p.position, p.in_ctrl, p.out_ctrl, p.tilt);
        }
    }
    Some(build_curve3d_sync_command(
        node,
        &rebuilt,
        "Move Curve3D Handle",
    ))
}

/// Generates an [`EditorCommand`] appending a Bezier control point to `Path3D`.
#[must_use]
pub fn add_curve3d_point_command(node: &IrNode, position: [f32; 3]) -> EditorCommand {
    let mut curve = read_curve3d_from_node(node);
    curve.add_point(position, [-0.8, 0.0, 0.0], [0.8, 0.0, 0.0], 0.0);
    build_curve3d_sync_command(node, &curve, "Add Curve3D Point")
}

/// Generates an [`EditorCommand`] removing `point_idx` from `Path3D` (keeping at least 2 points).
#[must_use]
pub fn remove_curve3d_point_command(node: &IrNode, point_idx: usize) -> Option<EditorCommand> {
    let mut curve = read_curve3d_from_node(node);
    if curve.point_count() <= 2 || point_idx >= curve.point_count() {
        return None;
    }
    let _ = curve.remove_point(point_idx);
    Some(build_curve3d_sync_command(
        node,
        &curve,
        "Remove Curve3D Point",
    ))
}

/// Generates an [`EditorCommand`] updating `tilt` (radians) at `point_idx`.
#[must_use]
pub fn set_curve3d_point_tilt_command(
    node: &IrNode,
    point_idx: usize,
    tilt_rad: f32,
) -> Option<EditorCommand> {
    let curve = read_curve3d_from_node(node);
    let pts = curve.points();
    if point_idx >= pts.len() {
        return None;
    }
    let mut rebuilt = Curve3D::new();
    rebuilt.closed = curve.closed;
    rebuilt.bake_interval = curve.bake_interval;
    for (idx, p) in pts.iter().enumerate() {
        let tilt = if idx == point_idx { tilt_rad } else { p.tilt };
        rebuilt.add_point(p.position, p.in_ctrl, p.out_ctrl, tilt);
    }
    Some(build_curve3d_sync_command(
        node,
        &rebuilt,
        "Set Curve3D Tilt",
    ))
}

/// Generates an [`EditorCommand`] toggling whether `Curve3D` forms a closed loop.
#[must_use]
pub fn toggle_curve3d_closed_command(node: &IrNode) -> EditorCommand {
    let mut curve = read_curve3d_from_node(node);
    curve.closed = !curve.closed;
    build_curve3d_sync_command(node, &curve, "Toggle Curve3D Closed")
}

/// Computes world-space 3D wireframe segments for Light / Probe / Decal / FogVolume gizmos.
#[must_use]
pub fn compute_spatial_gizmo_segments(node: &IrNode) -> Vec<(Vec3, Vec3)> {
    let Some(kind) = classify_spatial_gizmo(node) else {
        return Vec::new();
    };
    let pos = read_vec3(node, "position", Vec3::ZERO);
    let (right, up, forward) = node_basis_axes(node);
    let mut segs = Vec::new();

    match kind {
        GodotSpatialGizmoKind::DirectionalLight3D => {
            let dir = -forward;
            let ring_r = 0.65;
            push_circle_segments(&mut segs, pos, right, up, ring_r, 16);
            for (ox, oy) in [(-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)] {
                let start = pos + right * ox + up * oy;
                let end = start + dir * 2.5;
                segs.push((start, end));
                segs.push((end, end - dir * 0.35 + right * 0.14));
                segs.push((end, end - dir * 0.35 - right * 0.14));
            }
        }
        GodotSpatialGizmoKind::OmniLight3D => {
            let range = read_f32(node, "omni_range", 5.0).max(0.25);
            push_circle_segments(&mut segs, pos, right, up, range, 24);
            push_circle_segments(&mut segs, pos, right, forward, range, 24);
            push_circle_segments(&mut segs, pos, up, forward, range, 24);
        }
        GodotSpatialGizmoKind::SpotLight3D => {
            let range = read_f32(node, "spot_range", 5.0).max(0.25);
            let angle_deg = read_f32(node, "spot_angle", 45.0).clamp(2.0, 175.0);
            let radius = range * angle_deg.to_radians().tan();
            let dir = -forward;
            let end_center = pos + dir * range;
            push_circle_segments(&mut segs, end_center, right, up, radius, 24);
            for k in 0..8 {
                let theta = k as f32 * (TAU / 8.0);
                let rim = end_center + (right * theta.cos() + up * theta.sin()) * radius;
                segs.push((pos, rim));
            }
        }
        GodotSpatialGizmoKind::ReflectionProbe | GodotSpatialGizmoKind::VoxelGI => {
            let size = read_vec3(node, "size", Vec3::splat(20.0)).max(Vec3::splat(0.2));
            push_oriented_box_segments(&mut segs, pos, right, up, forward, size * 0.5);
            push_circle_segments(&mut segs, pos, right, up, 0.5, 16);
            push_circle_segments(&mut segs, pos, up, forward, 0.5, 16);
        }
        GodotSpatialGizmoKind::Decal => {
            let size = read_vec3(node, "size", Vec3::splat(2.0)).max(Vec3::splat(0.2));
            let half = size * 0.5;
            push_oriented_box_segments(&mut segs, pos, right, up, forward, half);
            // Downward -Y projection arrow indicating Decal projection axis
            let tip = pos - up * half.y;
            let top = pos + up * (half.y * 0.5);
            segs.push((top, tip));
            segs.push((tip, tip + up * 0.35 + right * 0.22));
            segs.push((tip, tip + up * 0.35 - right * 0.22));
        }
        GodotSpatialGizmoKind::FogVolume => {
            let size = read_vec3(node, "size", Vec3::splat(2.0)).max(Vec3::splat(0.2));
            let half = size * 0.5;
            let shape = match node.properties.get("shape") {
                Some(IrValue::I64(s)) => *s,
                _ => 0,
            };
            if shape == 0 {
                // Ellipsoid mode
                push_ellipse_segments(&mut segs, pos, right * half.x, up * half.y, 24);
                push_ellipse_segments(&mut segs, pos, right * half.x, forward * half.z, 24);
                push_ellipse_segments(&mut segs, pos, up * half.y, forward * half.z, 24);
            } else {
                push_oriented_box_segments(&mut segs, pos, right, up, forward, half);
            }
        }
    }

    segs
}

/// Evaluates normalized Godot `Tween` ease progress `0..1` (with overshoot for `Back`/`Elastic`/`Spring`).
#[must_use]
pub fn evaluate_tween_unit(
    transition: TweenTransitionPreset,
    ease: TweenEasePreset,
    t: f32,
) -> f32 {
    let x = t.clamp(0.0, 1.0);
    match ease {
        TweenEasePreset::In => eval_transition_in(transition, x),
        TweenEasePreset::Out => 1.0 - eval_transition_in(transition, 1.0 - x),
        TweenEasePreset::InOut => {
            if x < 0.5 {
                0.5 * eval_transition_in(transition, x * 2.0)
            } else {
                1.0 - 0.5 * eval_transition_in(transition, (1.0 - x) * 2.0)
            }
        }
        TweenEasePreset::OutIn => {
            if x < 0.5 {
                0.5 * (1.0 - eval_transition_in(transition, 1.0 - x * 2.0))
            } else {
                0.5 + 0.5 * eval_transition_in(transition, (x - 0.5) * 2.0)
            }
        }
    }
}

fn eval_transition_in(tr: TweenTransitionPreset, x: f32) -> f32 {
    match tr {
        TweenTransitionPreset::Linear => x,
        TweenTransitionPreset::Sine => 1.0 - (x * PI * 0.5).cos(),
        TweenTransitionPreset::Quad => x * x,
        TweenTransitionPreset::Cubic => x * x * x,
        TweenTransitionPreset::Quart => x * x * x * x,
        TweenTransitionPreset::Quint => x * x * x * x * x,
        TweenTransitionPreset::Expo => {
            if x <= 0.0 {
                0.0
            } else {
                2.0_f32.powf(10.0 * (x - 1.0))
            }
        }
        TweenTransitionPreset::Circ => 1.0 - (1.0 - x * x).max(0.0).sqrt(),
        TweenTransitionPreset::Back => {
            let c1 = 1.70158;
            let c3 = c1 + 1.0;
            c3 * x * x * x - c1 * x * x
        }
        TweenTransitionPreset::Elastic => {
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                let c4 = TAU / 3.0;
                -(2.0_f32.powf(10.0 * x - 10.0)) * ((x * 10.0 - 10.75) * c4).sin()
            }
        }
        TweenTransitionPreset::Bounce => 1.0 - eval_bounce_out(1.0 - x),
        TweenTransitionPreset::Spring => {
            if x <= 0.0 {
                0.0
            } else if x >= 1.0 {
                1.0
            } else {
                1.0 - (-6.0 * (1.0 - x)).exp() * ((1.0 - x) * 18.0).cos()
            }
        }
    }
}

fn eval_bounce_out(mut x: f32) -> f32 {
    let n1 = 7.5625;
    let d1 = 2.75;
    if x < 1.0 / d1 {
        n1 * x * x
    } else if x < 2.0 / d1 {
        x -= 1.5 / d1;
        n1 * x * x + 0.75
    } else if x < 2.5 / d1 {
        x -= 2.25 / d1;
        n1 * x * x + 0.9375
    } else {
        x -= 2.625 / d1;
        n1 * x * x + 0.984_375
    }
}

// =========================================================================
// 3D Viewport Overlay Rendering
// =========================================================================

/// Renders Godot 3D overlays (CSG brushes, `Curve3D`/`Path3D`, `Light3D`, `ReflectionProbe`,
/// `Decal`, `FogVolume`) and executes any gizmo handle drags via `app.execute_command(...)`.
/// Returns `true` if a gizmo handle drag was actively handled this frame.
pub fn draw_viewport_3d_overlays(
    app: &mut ForeplayEditorApp,
    painter: &egui::Painter,
    rect: Rect,
    response: &egui::Response,
) -> bool {
    if !app.godot_gizmos.enabled {
        return false;
    }
    let camera = app.camera_3d;
    let nodes: Vec<(NodeId, IrNode)> = app
        .session
        .tree
        .active_scene
        .nodes
        .iter()
        .map(|(&id, n)| (id, n.clone()))
        .collect();
    let selected_id = app.selected_node;
    let mut emitted_commands = Vec::new();
    let mut consumed_drag = false;

    for (id, node) in &nodes {
        let is_selected = selected_id == Some(*id);

        if is_csg_node(node) {
            draw_csg_gizmo(painter, &camera, rect, node, is_selected);
        }

        if app.godot_gizmos.show_frustums_and_volumes
            && let Some(kind) = classify_spatial_gizmo(node)
            && let Some(cmd) =
                draw_spatial_gizmo(painter, &camera, rect, response, node, kind, is_selected)
        {
            consumed_drag = true;
            emitted_commands.push(cmd);
        }

        if is_path3d_node(node)
            && let Some(cmd) = draw_curve3d_overlay(
                &mut app.godot_gizmos.curve_editor,
                painter,
                &camera,
                rect,
                response,
                node,
                is_selected,
            )
        {
            consumed_drag = true;
            emitted_commands.push(cmd);
        }
    }

    for cmd in emitted_commands {
        app.execute_command(cmd);
    }
    consumed_drag
}

fn draw_csg_gizmo(
    painter: &egui::Painter,
    camera: &Camera3D,
    rect: Rect,
    node: &IrNode,
    is_selected: bool,
) {
    let op = read_csg_operation(node);
    let color = op.gizmo_color();
    let stroke_w = if is_selected { 2.4 } else { 1.5 };
    let pos = read_vec3(node, "position", Vec3::ZERO);
    let (right, up, forward) = node_basis_axes(node);
    let mut segs = Vec::new();

    match node.class_name.as_str() {
        "CSGSphere3D" => {
            let r = read_f32(node, "radius", 0.5).max(0.1);
            push_circle_segments(&mut segs, pos, right, up, r, 20);
            push_circle_segments(&mut segs, pos, right, forward, r, 20);
        }
        "CSGCylinder3D" => {
            let r = read_f32(node, "radius", 0.5).max(0.1);
            let h = read_f32(node, "height", 1.0).max(0.2);
            let top = pos + up * (h * 0.5);
            let bot = pos - up * (h * 0.5);
            push_circle_segments(&mut segs, top, right, forward, r, 20);
            push_circle_segments(&mut segs, bot, right, forward, r, 20);
            for k in 0..4 {
                let a = k as f32 * (PI * 0.5);
                let off = (right * a.cos() + forward * a.sin()) * r;
                segs.push((top + off, bot + off));
            }
        }
        "CSGTorus3D" => {
            let r_in = read_f32(node, "inner_radius", 0.5).max(0.1);
            let r_out = read_f32(node, "outer_radius", 1.0).max(r_in + 0.1);
            push_circle_segments(&mut segs, pos, right, forward, r_in, 24);
            push_circle_segments(&mut segs, pos, right, forward, r_out, 24);
        }
        _ => {
            let size = read_vec3(node, "size", Vec3::splat(1.0)).max(Vec3::splat(0.2));
            push_oriented_box_segments(&mut segs, pos, right, up, forward, size * 0.5);
        }
    }

    draw_world_segments(painter, camera, rect, &segs, Stroke::new(stroke_w, color));
    if is_selected && let Some(pt) = camera.project(pos + up * 0.85, rect) {
        painter.text(
            pt,
            Align2::CENTER_BOTTOM,
            op.badge(),
            FontId::proportional(11.0),
            color,
        );
    }
}

fn draw_spatial_gizmo(
    painter: &egui::Painter,
    camera: &Camera3D,
    rect: Rect,
    response: &egui::Response,
    node: &IrNode,
    kind: GodotSpatialGizmoKind,
    is_selected: bool,
) -> Option<EditorCommand> {
    let base_color = match kind {
        GodotSpatialGizmoKind::DirectionalLight3D
        | GodotSpatialGizmoKind::OmniLight3D
        | GodotSpatialGizmoKind::SpotLight3D => match node.properties.get("light_color") {
            Some(IrValue::Color(c)) => Color32::from_rgb(
                (c[0].clamp(0.0, 1.0) * 255.0) as u8,
                (c[1].clamp(0.0, 1.0) * 255.0) as u8,
                (c[2].clamp(0.0, 1.0) * 255.0) as u8,
            ),
            _ => COLOR_WARN_YELLOW,
        },
        GodotSpatialGizmoKind::ReflectionProbe | GodotSpatialGizmoKind::VoxelGI => CHROMA_CYAN_2D,
        GodotSpatialGizmoKind::Decal => CHROMA_VIOLET_ANIM,
        GodotSpatialGizmoKind::FogVolume => CHROMA_EMERALD_THREEJS,
    };

    let segs = compute_spatial_gizmo_segments(node);
    let width = if is_selected { 2.0 } else { 1.1 };
    draw_world_segments(painter, camera, rect, &segs, Stroke::new(width, base_color));

    if !is_selected {
        return None;
    }

    let pos = read_vec3(node, "position", Vec3::ZERO);
    let (_right, _up, forward) = node_basis_axes(node);
    let handle_spec = match kind {
        GodotSpatialGizmoKind::SpotLight3D => {
            let r = read_f32(node, "spot_range", 5.0);
            Some(("spot_range", pos - forward * r, r))
        }
        GodotSpatialGizmoKind::OmniLight3D => {
            let r = read_f32(node, "omni_range", 5.0);
            Some(("omni_range", pos + Vec3::X * r, r))
        }
        _ => None,
    };

    if let Some((prop_key, world_handle, current_val)) = handle_spec
        && let Some(screen_handle) = camera.project(world_handle, rect)
    {
        painter.circle_filled(screen_handle, 5.5, COLOR_WARN_YELLOW);
        let near_handle = response
            .hover_pos()
            .is_some_and(|p| p.distance(screen_handle) < 18.0);
        if near_handle && response.dragged_by(PointerButton::Primary) {
            let delta = response.drag_delta();
            if delta.length_sq() > 0.0 {
                let next_range = (current_val + (delta.x - delta.y) * 0.05).clamp(0.5, 100.0);
                return Some(EditorCommand::SetProperty {
                    node_id: node.id,
                    key: prop_key.to_owned(),
                    old_value: node.properties.get(prop_key).cloned(),
                    new_value: Some(IrValue::F64(f64::from(next_range))),
                });
            }
        }
    }
    None
}

fn draw_curve3d_overlay(
    curve_state: &mut Curve3DGizmoState,
    painter: &egui::Painter,
    camera: &Camera3D,
    rect: Rect,
    response: &egui::Response,
    node: &IrNode,
    is_selected: bool,
) -> Option<EditorCommand> {
    let mut curve = read_curve3d_from_node(node);
    let node_pos = read_vec3(node, "position", Vec3::ZERO);
    let (right, up, forward) = node_basis_axes(node);
    let local_to_world = |local: [f32; 3]| -> Vec3 {
        node_pos + right * local[0] + up * local[1] + (-forward) * local[2]
    };

    // 1. Draw tessellated curve segments
    let tess = curve.tessellate(4, 10.0);
    let line_color = if is_selected {
        CHROMA_AMBER_AUDIO
    } else {
        CHROMA_CYAN_2D
    };
    let mut prev: Option<Pos2> = None;
    for pt in &tess {
        let screen = camera.project(local_to_world(*pt), rect);
        if let (Some(a), Some(b)) = (prev, screen) {
            painter.line_segment(
                [a, b],
                Stroke::new(if is_selected { 2.4 } else { 1.5 }, line_color),
            );
        }
        prev = screen;
    }

    // 2. Optional Bishop parallel-transport frame triads along baked arc length
    let total_len = curve.get_baked_length();
    if is_selected && curve_state.show_bishop_frames && total_len > 1e-3 {
        let steps = 5usize;
        for s in 0..=steps {
            let d = total_len * (s as f32 / steps as f32);
            let sample = curve.sample_baked_with_rotation(d, false, true);
            let origin = local_to_world(sample.position);
            let frame_len = 0.45;
            let axes = [
                (sample.right, COLOR_AXIS_X),
                (sample.up, COLOR_AXIS_Y),
                (sample.forward, COLOR_AXIS_Z),
            ];
            for (vec, col) in axes {
                let end_world = local_to_world([
                    sample.position[0] + vec[0] * frame_len,
                    sample.position[1] + vec[1] * frame_len,
                    sample.position[2] + vec[2] * frame_len,
                ]);
                if let (Some(a), Some(b)) = (
                    camera.project(origin, rect),
                    camera.project(end_world, rect),
                ) {
                    painter.line_segment([a, b], Stroke::new(1.4, col));
                }
            }
        }

        // PathFollow preview marker
        let preview_pos = curve.sample_baked(
            total_len * curve_state.preview_progress_ratio.clamp(0.0, 1.0),
            false,
        );
        if let Some(p2) = camera.project(local_to_world(preview_pos), rect) {
            painter.circle_stroke(p2, 7.0, Stroke::new(2.0, COLOR_SUCCESS_GREEN));
        }
    }

    if !is_selected {
        return None;
    }

    // 3. Control points & tangent handle rendering + click/drag editing
    let pointer_pos = response.hover_pos();
    let clicked = response.clicked_by(PointerButton::Primary);
    let dragging = response.dragged_by(PointerButton::Primary);
    let drag_delta = response.drag_delta();
    let mut command_out = None;

    for (idx, cp) in curve.points().iter().enumerate() {
        let pt_world = local_to_world(cp.position);
        let in_world = local_to_world([
            cp.position[0] + cp.in_ctrl[0],
            cp.position[1] + cp.in_ctrl[1],
            cp.position[2] + cp.in_ctrl[2],
        ]);
        let out_world = local_to_world([
            cp.position[0] + cp.out_ctrl[0],
            cp.position[1] + cp.out_ctrl[1],
            cp.position[2] + cp.out_ctrl[2],
        ]);

        let pt_2d = camera.project(pt_world, rect);
        let in_2d = camera.project(in_world, rect);
        let out_2d = camera.project(out_world, rect);

        if curve_state.show_tangent_arms {
            if let (Some(a), Some(b)) = (pt_2d, in_2d) {
                painter.line_segment([a, b], Stroke::new(1.2, COLOR_TEXT_MUTED));
                let active = curve_state.selected_point == Some(idx)
                    && curve_state.active_handle == CurveHandleKind::InTangent;
                painter.rect_filled(
                    Rect::from_center_size(b, Vec2::splat(if active { 9.0 } else { 7.0 })),
                    1.0,
                    if active {
                        COLOR_WARN_YELLOW
                    } else {
                        CHROMA_AMBER_AUDIO
                    },
                );
                if clicked && pointer_pos.is_some_and(|mp| mp.distance(b) < 10.0) {
                    curve_state.selected_point = Some(idx);
                    curve_state.active_handle = CurveHandleKind::InTangent;
                }
            }
            if let (Some(a), Some(b)) = (pt_2d, out_2d) {
                painter.line_segment([a, b], Stroke::new(1.2, COLOR_TEXT_MUTED));
                let active = curve_state.selected_point == Some(idx)
                    && curve_state.active_handle == CurveHandleKind::OutTangent;
                painter.rect_filled(
                    Rect::from_center_size(b, Vec2::splat(if active { 9.0 } else { 7.0 })),
                    1.0,
                    if active {
                        COLOR_WARN_YELLOW
                    } else {
                        COLOR_SUCCESS_GREEN
                    },
                );
                if clicked && pointer_pos.is_some_and(|mp| mp.distance(b) < 10.0) {
                    curve_state.selected_point = Some(idx);
                    curve_state.active_handle = CurveHandleKind::OutTangent;
                }
            }
        }

        if let Some(p2) = pt_2d {
            let active = curve_state.selected_point == Some(idx)
                && curve_state.active_handle == CurveHandleKind::Position;
            painter.circle_filled(
                p2,
                if active { 6.5 } else { 5.0 },
                if active {
                    COLOR_WARN_YELLOW
                } else {
                    CHROMA_CYAN_2D
                },
            );
            if clicked && pointer_pos.is_some_and(|mp| mp.distance(p2) < 11.0) {
                curve_state.selected_point = Some(idx);
                curve_state.active_handle = CurveHandleKind::Position;
            }
        }

        if dragging
            && drag_delta.length_sq() > 0.0
            && curve_state.selected_point == Some(idx)
            && let Some(mp) = pointer_pos
        {
            let target_2d = match curve_state.active_handle {
                CurveHandleKind::Position => pt_2d,
                CurveHandleKind::InTangent => in_2d,
                CurveHandleKind::OutTangent => out_2d,
            };
            if target_2d.is_some_and(|h| h.distance(mp) < 22.0) {
                let step_x = drag_delta.x * 0.03;
                let step_y = -drag_delta.y * 0.03;
                let current_local = match curve_state.active_handle {
                    CurveHandleKind::Position => cp.position,
                    CurveHandleKind::InTangent => cp.in_ctrl,
                    CurveHandleKind::OutTangent => cp.out_ctrl,
                };
                let next_local = [
                    current_local[0] + step_x,
                    current_local[1] + step_y,
                    current_local[2],
                ];
                command_out =
                    move_curve3d_handle_command(node, idx, curve_state.active_handle, next_local);
            }
        }
    }

    command_out
}

// =========================================================================
// Inspector Widgets (CSG, Curve3D, Light/Probe, Tween, FastNoiseLite, StyleBoxFlat)
// =========================================================================

/// Renders contextual Godot gizmo controls (for selected node) plus live Theme/Resource preview
/// widgets (`Tween`, `FastNoiseLite` + `Gradient1D`, `StyleBoxFlat`) inside the Inspector dock.
pub fn show_inspector_godot_widgets(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    selected_node: Option<&IrNode>,
) {
    ui.separator();
    ui.horizontal(|ui| {
        ui.label(
            RichText::new("Godot Gizmos & Live Previews")
                .strong()
                .color(COLOR_ACCENT_BLUE),
        );
        ui.checkbox(&mut app.godot_gizmos.enabled, "3D Gizmos");
    });

    if let Some(node) = selected_node {
        if is_csg_node(node) {
            render_csg_inspector_card(app, ui, node);
        }
        if is_path3d_node(node) {
            render_curve3d_inspector_card(app, ui, node);
        }
        if let Some(kind) = classify_spatial_gizmo(node) {
            render_spatial_gadget_inspector_card(app, ui, node, kind);
        }
    }

    ui.collapsing("Tween Curve Previewer", |ui| {
        render_tween_preview_widget(app, ui, selected_node);
    });

    ui.collapsing("FastNoiseLite & Gradient1D Preview", |ui| {
        render_fast_noise_preview_widget(app, ui, selected_node);
    });

    ui.collapsing("StyleBoxFlat Live Preview", |ui| {
        render_stylebox_preview_widget(app, ui, selected_node);
    });
}

fn render_csg_inspector_card(app: &mut ForeplayEditorApp, ui: &mut Ui, node: &IrNode) {
    ui.group(|ui| {
        let current_op = read_csg_operation(node);
        ui.label(RichText::new("CSG Boolean Operation").strong());
        ui.horizontal(|ui| {
            for op in CsgBooleanOp::ALL {
                if ui
                    .selectable_label(
                        current_op == op,
                        RichText::new(op.label()).color(op.gizmo_color()),
                    )
                    .clicked()
                    && current_op != op
                {
                    app.execute_command(set_csg_operation_command(node, op));
                }
            }
        });

        let mut use_collision = matches!(
            node.properties.get("use_collision"),
            Some(IrValue::Bool(true))
        );
        if ui.checkbox(&mut use_collision, "Use Collision").changed() {
            app.execute_command(set_csg_use_collision_command(node, use_collision));
        }
    });
}

fn render_curve3d_inspector_card(app: &mut ForeplayEditorApp, ui: &mut Ui, node: &IrNode) {
    ui.group(|ui| {
        let curve = read_curve3d_from_node(node);
        let pts = curve.points();
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Curve3D ({} pts)", pts.len())).strong());
            if ui.small_button("+ Point").clicked() {
                let last = pts.last().map_or([0.0, 0.0, 0.0], |p| p.position);
                let cmd = add_curve3d_point_command(node, [last[0] + 2.0, last[1], last[2]]);
                app.execute_command(cmd);
                app.godot_gizmos.curve_editor.selected_point = Some(pts.len());
            }
            if let Some(sel) = app.godot_gizmos.curve_editor.selected_point
                && pts.len() > 2
                && ui.small_button("- Point").clicked()
                && let Some(cmd) = remove_curve3d_point_command(node, sel)
            {
                app.execute_command(cmd);
                app.godot_gizmos.curve_editor.selected_point = Some(sel.saturating_sub(1));
            }
        });

        ui.horizontal(|ui| {
            let mut closed = curve.closed;
            if ui.checkbox(&mut closed, "Closed").changed() {
                app.execute_command(toggle_curve3d_closed_command(node));
            }
            ui.checkbox(
                &mut app.godot_gizmos.curve_editor.show_tangent_arms,
                "Tangents",
            );
            ui.checkbox(
                &mut app.godot_gizmos.curve_editor.show_bishop_frames,
                "Bishop Frames",
            );
        });

        if !pts.is_empty() {
            let sel = app
                .godot_gizmos
                .curve_editor
                .selected_point
                .unwrap_or(0)
                .min(pts.len() - 1);
            app.godot_gizmos.curve_editor.selected_point = Some(sel);
            let p = pts[sel];

            ui.horizontal(|ui| {
                ui.label(format!("Point #{sel}:"));
                for idx in 0..pts.len() {
                    ui.selectable_value(
                        &mut app.godot_gizmos.curve_editor.selected_point,
                        Some(idx),
                        format!("{idx}"),
                    );
                }
            });

            let mut pos = p.position;
            let mut in_t = p.in_ctrl;
            let mut out_t = p.out_ctrl;
            let mut tilt = p.tilt;

            ui.horizontal(|ui| {
                ui.label("Pos:");
                let pos_changed = ui.add(DragValue::new(&mut pos[0]).speed(0.05)).changed()
                    || ui.add(DragValue::new(&mut pos[1]).speed(0.05)).changed()
                    || ui.add(DragValue::new(&mut pos[2]).speed(0.05)).changed();
                if pos_changed
                    && let Some(cmd) =
                        move_curve3d_handle_command(node, sel, CurveHandleKind::Position, pos)
                {
                    app.execute_command(cmd);
                }
            });
            ui.horizontal(|ui| {
                ui.label("In:");
                let in_changed = ui.add(DragValue::new(&mut in_t[0]).speed(0.05)).changed()
                    || ui.add(DragValue::new(&mut in_t[1]).speed(0.05)).changed()
                    || ui.add(DragValue::new(&mut in_t[2]).speed(0.05)).changed();
                if in_changed
                    && let Some(cmd) =
                        move_curve3d_handle_command(node, sel, CurveHandleKind::InTangent, in_t)
                {
                    app.execute_command(cmd);
                }
            });
            ui.horizontal(|ui| {
                ui.label("Out:");
                let out_changed = ui.add(DragValue::new(&mut out_t[0]).speed(0.05)).changed()
                    || ui.add(DragValue::new(&mut out_t[1]).speed(0.05)).changed()
                    || ui.add(DragValue::new(&mut out_t[2]).speed(0.05)).changed();
                if out_changed
                    && let Some(cmd) =
                        move_curve3d_handle_command(node, sel, CurveHandleKind::OutTangent, out_t)
                {
                    app.execute_command(cmd);
                }
            });
            if ui
                .add(egui::Slider::new(&mut tilt, -PI..=PI).text("Tilt (rad)"))
                .changed()
                && let Some(cmd) = set_curve3d_point_tilt_command(node, sel, tilt)
            {
                app.execute_command(cmd);
            }
        }

        ui.add(
            egui::Slider::new(
                &mut app.godot_gizmos.curve_editor.preview_progress_ratio,
                0.0..=1.0,
            )
            .text("PathFollow Preview"),
        );
    });
}

fn render_spatial_gadget_inspector_card(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    node: &IrNode,
    kind: GodotSpatialGizmoKind,
) {
    ui.group(|ui| {
        ui.label(RichText::new(format!("{kind:?} Gizmo")).strong());
        match kind {
            GodotSpatialGizmoKind::SpotLight3D => {
                let mut range = read_f32(node, "spot_range", 5.0);
                let mut angle = read_f32(node, "spot_angle", 45.0);
                if ui
                    .add(egui::Slider::new(&mut range, 0.5..=60.0).text("Spot Range"))
                    .changed()
                {
                    app.execute_command(set_f64_prop_cmd(node, "spot_range", f64::from(range)));
                }
                if ui
                    .add(egui::Slider::new(&mut angle, 5.0..=170.0).text("Spot Angle"))
                    .changed()
                {
                    app.execute_command(set_f64_prop_cmd(node, "spot_angle", f64::from(angle)));
                }
            }
            GodotSpatialGizmoKind::OmniLight3D => {
                let mut range = read_f32(node, "omni_range", 5.0);
                if ui
                    .add(egui::Slider::new(&mut range, 0.5..=60.0).text("Omni Range"))
                    .changed()
                {
                    app.execute_command(set_f64_prop_cmd(node, "omni_range", f64::from(range)));
                }
            }
            GodotSpatialGizmoKind::DirectionalLight3D => {
                let mut energy = read_f32(node, "light_energy", 1.0);
                if ui
                    .add(egui::Slider::new(&mut energy, 0.0..=16.0).text("Light Energy"))
                    .changed()
                {
                    app.execute_command(set_f64_prop_cmd(node, "light_energy", f64::from(energy)));
                }
            }
            GodotSpatialGizmoKind::ReflectionProbe
            | GodotSpatialGizmoKind::VoxelGI
            | GodotSpatialGizmoKind::Decal
            | GodotSpatialGizmoKind::FogVolume => {
                let mut size = read_vec3(node, "size", Vec3::splat(2.0));
                ui.horizontal(|ui| {
                    ui.label("Extents:");
                    if ui.add(DragValue::new(&mut size.x).speed(0.1)).changed()
                        || ui.add(DragValue::new(&mut size.y).speed(0.1)).changed()
                        || ui.add(DragValue::new(&mut size.z).speed(0.1)).changed()
                    {
                        app.execute_command(EditorCommand::SetProperty {
                            node_id: node.id,
                            key: "size".into(),
                            old_value: node.properties.get("size").cloned(),
                            new_value: Some(IrValue::Vec3([size.x, size.y, size.z])),
                        });
                    }
                });
            }
        }
    });
}

fn render_tween_preview_widget(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    selected_node: Option<&IrNode>,
) {
    let previews = &mut app.godot_gizmos.previews;
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("tween_trans_combo")
            .selected_text(previews.tween_transition.label())
            .show_ui(ui, |ui| {
                for tr in TweenTransitionPreset::ALL {
                    ui.selectable_value(&mut previews.tween_transition, tr, tr.label());
                }
            });
        egui::ComboBox::from_id_salt("tween_ease_combo")
            .selected_text(previews.tween_ease.label())
            .show_ui(ui, |ui| {
                for ez in TweenEasePreset::ALL {
                    ui.selectable_value(&mut previews.tween_ease, ez, ez.label());
                }
            });
    });

    if previews.tween_playing {
        previews.tween_playhead = (previews.tween_playhead + 0.015) % 1.0;
        ui.ctx().request_repaint();
    }

    let (plot_rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(120.0), 86.0),
        Sense::hover(),
    );
    let painter = ui.painter_at(plot_rect);
    painter.rect_filled(plot_rect, 4.0, COLOR_BG_DARK);
    painter.rect_stroke(
        plot_rect,
        4.0,
        Stroke::new(1.0, COLOR_BORDER),
        egui::StrokeKind::Inside,
    );

    let inner = plot_rect.shrink(10.0);
    let mut prev_pt = None;
    let steps = 48usize;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let y_norm = evaluate_tween_unit(previews.tween_transition, previews.tween_ease, t);
        let mapped_y = inner.bottom() - (y_norm.clamp(-0.35, 1.35)) * inner.height();
        let pt = Pos2::new(inner.left() + t * inner.width(), mapped_y);
        if let Some(a) = prev_pt {
            painter.line_segment([a, pt], Stroke::new(2.0, CHROMA_VIOLET_ANIM));
        }
        prev_pt = Some(pt);
    }

    let head_t = previews.tween_playhead;
    let head_y = evaluate_tween_unit(previews.tween_transition, previews.tween_ease, head_t);
    let head_pt = Pos2::new(
        inner.left() + head_t * inner.width(),
        inner.bottom() - (head_y.clamp(-0.35, 1.35)) * inner.height(),
    );
    painter.circle_filled(head_pt, 4.5, COLOR_WARN_YELLOW);

    ui.horizontal(|ui| {
        if ui
            .small_button(if previews.tween_playing {
                "Pause"
            } else {
                "Play"
            })
            .clicked()
        {
            previews.tween_playing = !previews.tween_playing;
        }
        ui.add(egui::Slider::new(&mut previews.tween_playhead, 0.0..=1.0).show_value(true));
    });

    if let Some(node) = selected_node
        && ui.small_button("Sync Tween Preset to Node").clicked()
    {
        let cmd = EditorCommand::Batch {
            label: "Sync Tween Preset".into(),
            commands: vec![
                EditorCommand::SetProperty {
                    node_id: node.id,
                    key: "tween_transition".into(),
                    old_value: node.properties.get("tween_transition").cloned(),
                    new_value: Some(IrValue::String(previews.tween_transition.label().into())),
                },
                EditorCommand::SetProperty {
                    node_id: node.id,
                    key: "tween_ease".into(),
                    old_value: node.properties.get("tween_ease").cloned(),
                    new_value: Some(IrValue::String(previews.tween_ease.label().into())),
                },
            ],
        };
        app.execute_command(cmd);
    }
}

fn render_fast_noise_preview_widget(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    selected_node: Option<&IrNode>,
) {
    let previews = &mut app.godot_gizmos.previews;
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("noise_type_combo")
            .selected_text(format!("{:?}", previews.noise.noise_type))
            .show_ui(ui, |ui| {
                for nt in [
                    NoiseType::OpenSimplex2,
                    NoiseType::OpenSimplex2S,
                    NoiseType::Cellular,
                    NoiseType::Perlin,
                    NoiseType::ValueCubic,
                    NoiseType::Value,
                ] {
                    ui.selectable_value(&mut previews.noise.noise_type, nt, format!("{nt:?}"));
                }
            });
        egui::ComboBox::from_id_salt("fractal_type_combo")
            .selected_text(format!("{:?}", previews.noise.fractal_type))
            .show_ui(ui, |ui| {
                for ft in [
                    FractalType::None,
                    FractalType::Fbm,
                    FractalType::Ridged,
                    FractalType::PingPong,
                ] {
                    ui.selectable_value(&mut previews.noise.fractal_type, ft, format!("{ft:?}"));
                }
            });
    });

    ui.horizontal(|ui| {
        ui.label("Seed:");
        ui.add(DragValue::new(&mut previews.noise.seed).speed(1));
        ui.checkbox(&mut previews.noise.domain_warp_enabled, "Domain Warp");
    });
    ui.add(
        egui::Slider::new(&mut previews.noise.frequency, 0.001..=0.25)
            .logarithmic(true)
            .text("Frequency"),
    );
    ui.add(egui::Slider::new(&mut previews.noise.fractal_octaves, 1..=8).text("Octaves"));

    let size = previews.noise_preview_size.clamp(8, 128);
    let rgba = previews.refresh_noise_preview();
    let img = ColorImage::from_rgba_unmultiplied([size, size], rgba);
    let tex = ui
        .ctx()
        .load_texture("inspector_fast_noise_preview", img, TextureOptions::LINEAR);
    ui.horizontal(|ui| {
        ui.image((tex.id(), Vec2::splat(72.0)));
        ui.vertical(|ui| {
            ui.label(
                RichText::new("Gradient1D Tint Ramp")
                    .small()
                    .color(COLOR_TEXT_MUTED),
            );
            let (ramp_rect, _) = ui.allocate_exact_size(Vec2::new(120.0, 18.0), Sense::hover());
            let painter = ui.painter_at(ramp_rect);
            let slices = 24usize;
            let sw = ramp_rect.width() / slices as f32;
            for i in 0..slices {
                let c = previews
                    .noise_tint_ramp
                    .sample(i as f32 / (slices - 1) as f32);
                let col = Color32::from_rgb(
                    (c[0] * 255.0) as u8,
                    (c[1] * 255.0) as u8,
                    (c[2] * 255.0) as u8,
                );
                let r = Rect::from_min_size(
                    Pos2::new(ramp_rect.left() + i as f32 * sw, ramp_rect.top()),
                    Vec2::new(sw + 0.5, ramp_rect.height()),
                );
                painter.rect_filled(r, 0.0, col);
            }
        });
    });

    if let Some(node) = selected_node
        && ui.small_button("Sync Noise Params to Node").clicked()
    {
        let seed = i64::from(previews.noise.seed);
        let freq = f64::from(previews.noise.frequency);
        let cmd = EditorCommand::Batch {
            label: "Sync FastNoiseLite Params".into(),
            commands: vec![
                EditorCommand::SetProperty {
                    node_id: node.id,
                    key: "noise_seed".into(),
                    old_value: node.properties.get("noise_seed").cloned(),
                    new_value: Some(IrValue::I64(seed)),
                },
                EditorCommand::SetProperty {
                    node_id: node.id,
                    key: "frequency".into(),
                    old_value: node.properties.get("frequency").cloned(),
                    new_value: Some(IrValue::F64(freq)),
                },
            ],
        };
        app.execute_command(cmd);
    }
}

fn render_stylebox_preview_widget(
    app: &mut ForeplayEditorApp,
    ui: &mut Ui,
    selected_node: Option<&IrNode>,
) {
    let sb = &mut app.godot_gizmos.previews.stylebox;
    ui.horizontal(|ui| {
        ui.label("Fill:");
        ui.color_edit_button_rgba_unmultiplied(&mut sb.bg_color);
        ui.label("Border:");
        ui.color_edit_button_rgba_unmultiplied(&mut sb.border_color);
    });
    ui.add(egui::Slider::new(&mut sb.corner_radius, 0.0..=24.0).text("Corner Radius"));
    ui.add(egui::Slider::new(&mut sb.border_width, 0.0..=6.0).text("Border Width"));
    ui.add(egui::Slider::new(&mut sb.shadow_size, 0.0..=12.0).text("Shadow Size"));

    let (box_rect, _) = ui.allocate_exact_size(
        Vec2::new(ui.available_width().max(120.0), 54.0),
        Sense::hover(),
    );
    let painter = ui.painter_at(box_rect);
    let inner = box_rect.shrink(6.0);
    let radius = CornerRadius::same(sb.corner_radius.round().clamp(0.0, 255.0) as u8);
    if sb.shadow_size > 0.1 {
        let shadow_col = f32_rgba_to_color32(sb.shadow_color);
        painter.rect_filled(
            inner.translate(Vec2::splat(sb.shadow_size * 0.4)),
            radius,
            shadow_col,
        );
    }
    painter.rect(
        inner,
        radius,
        f32_rgba_to_color32(sb.bg_color),
        Stroke::new(sb.border_width, f32_rgba_to_color32(sb.border_color)),
        egui::StrokeKind::Inside,
    );
    painter.text(
        inner.center(),
        Align2::CENTER_CENTER,
        &sb.preview_text,
        FontId::proportional(11.5),
        COLOR_TEXT_NORMAL,
    );

    if let Some(node) = selected_node
        && ui.small_button("Sync StyleBoxFlat to Node").clicked()
    {
        let bg = sb.bg_color;
        let corner = f64::from(sb.corner_radius);
        let cmd = EditorCommand::Batch {
            label: "Sync StyleBoxFlat".into(),
            commands: vec![
                EditorCommand::SetProperty {
                    node_id: node.id,
                    key: "bg_color".into(),
                    old_value: node.properties.get("bg_color").cloned(),
                    new_value: Some(IrValue::Color(bg)),
                },
                EditorCommand::SetProperty {
                    node_id: node.id,
                    key: "corner_radius".into(),
                    old_value: node.properties.get("corner_radius").cloned(),
                    new_value: Some(IrValue::F64(corner)),
                },
            ],
        };
        app.execute_command(cmd);
    }
}

// =========================================================================
// Internal Math & Projection Utilities
// =========================================================================

fn read_vec3(node: &IrNode, key: &str, default: Vec3) -> Vec3 {
    match node.properties.get(key) {
        Some(IrValue::Vec3(v)) => Vec3::new(v[0], v[1], v[2]),
        _ => default,
    }
}

fn read_f32(node: &IrNode, key: &str, default: f32) -> f32 {
    match node.properties.get(key) {
        Some(IrValue::F64(v)) => *v as f32,
        Some(IrValue::I64(v)) => *v as f32,
        _ => default,
    }
}

fn read_vec3_array(val: Option<&IrValue>) -> Vec<[f32; 3]> {
    match val {
        Some(IrValue::Array(items)) => items
            .iter()
            .filter_map(|v| match v {
                IrValue::Vec3(arr) => Some(*arr),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn read_f64_array(val: Option<&IrValue>) -> Vec<f64> {
    match val {
        Some(IrValue::Array(items)) => items
            .iter()
            .filter_map(|v| match v {
                IrValue::F64(n) => Some(*n),
                IrValue::I64(n) => Some(*n as f64),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn node_basis_axes(node: &IrNode) -> (Vec3, Vec3, Vec3) {
    let q = match node.properties.get("rotation") {
        Some(IrValue::Quat(q)) => Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize(),
        Some(IrValue::Vec3(euler)) => {
            Quat::from_euler(bevy_math::EulerRot::YXZ, euler[1], euler[0], euler[2])
        }
        _ => Quat::IDENTITY,
    };
    (q * Vec3::X, q * Vec3::Y, q * Vec3::Z)
}

fn set_f64_prop_cmd(node: &IrNode, key: &str, val: f64) -> EditorCommand {
    EditorCommand::SetProperty {
        node_id: node.id,
        key: key.to_owned(),
        old_value: node.properties.get(key).cloned(),
        new_value: Some(IrValue::F64(val)),
    }
}

fn f32_rgba_to_color32(c: [f32; 4]) -> Color32 {
    Color32::from_rgba_unmultiplied(
        (c[0].clamp(0.0, 1.0) * 255.0) as u8,
        (c[1].clamp(0.0, 1.0) * 255.0) as u8,
        (c[2].clamp(0.0, 1.0) * 255.0) as u8,
        (c[3].clamp(0.0, 1.0) * 255.0) as u8,
    )
}

fn push_circle_segments(
    out: &mut Vec<(Vec3, Vec3)>,
    center: Vec3,
    axis_a: Vec3,
    axis_b: Vec3,
    radius: f32,
    segments: usize,
) {
    push_ellipse_segments(out, center, axis_a * radius, axis_b * radius, segments);
}

fn push_ellipse_segments(
    out: &mut Vec<(Vec3, Vec3)>,
    center: Vec3,
    vec_a: Vec3,
    vec_b: Vec3,
    segments: usize,
) {
    let n = segments.max(6);
    for i in 0..n {
        let a0 = (i as f32 / n as f32) * TAU;
        let a1 = ((i + 1) as f32 / n as f32) * TAU;
        let p0 = center + vec_a * a0.cos() + vec_b * a0.sin();
        let p1 = center + vec_a * a1.cos() + vec_b * a1.sin();
        out.push((p0, p1));
    }
}

fn push_oriented_box_segments(
    out: &mut Vec<(Vec3, Vec3)>,
    center: Vec3,
    right: Vec3,
    up: Vec3,
    forward: Vec3,
    half: Vec3,
) {
    let rx = right * half.x;
    let uy = up * half.y;
    let fz = forward * half.z;
    let v = [
        center - rx - uy - fz,
        center + rx - uy - fz,
        center + rx + uy - fz,
        center - rx + uy - fz,
        center - rx - uy + fz,
        center + rx - uy + fz,
        center + rx + uy + fz,
        center - rx + uy + fz,
    ];
    for &(a, b) in &[
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ] {
        out.push((v[a], v[b]));
    }
}

fn draw_world_segments(
    painter: &egui::Painter,
    camera: &Camera3D,
    rect: Rect,
    segs: &[(Vec3, Vec3)],
    stroke: Stroke,
) {
    for &(a, b) in segs {
        if let (Some(pa), Some(pb)) = (camera.project(a, rect), camera.project(b, rect)) {
            painter.line_segment([pa, pb], stroke);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use foreplay_harness::HarnessSession;
    use foreplay_ir::IrScene;
    use std::collections::BTreeMap;

    fn make_test_node(idx: u32, name: &str, class_name: &str) -> IrNode {
        IrNode {
            id: NodeId::new(idx, 1).unwrap(),
            name: name.into(),
            class_name: class_name.into(),
            parent: None,
            instance_scene: None,
            properties: BTreeMap::new(),
            groups: Vec::new(),
        }
    }

    #[test]
    fn csg_boolean_commands_roundtrip_via_editor_command_undo() {
        let mut session = HarnessSession::new(IrScene::new("CsgTest"));
        let node = make_test_node(1, "Brush", "CSGBox3D");
        let id = node.id;
        session.execute(EditorCommand::InsertNode { node }).unwrap();

        let stored = session.tree.active_scene.nodes.get(&id).unwrap().clone();
        assert_eq!(read_csg_operation(&stored), CsgBooleanOp::Union);

        session
            .execute(set_csg_operation_command(
                &stored,
                CsgBooleanOp::Subtraction,
            ))
            .unwrap();
        let after_sub = session.tree.active_scene.nodes.get(&id).unwrap().clone();
        assert_eq!(read_csg_operation(&after_sub), CsgBooleanOp::Subtraction);

        assert!(session.undo().unwrap());
        let after_undo = session.tree.active_scene.nodes.get(&id).unwrap();
        assert_eq!(read_csg_operation(after_undo), CsgBooleanOp::Union);
    }

    #[test]
    fn curve3d_gizmo_edits_sync_through_editor_command_and_undo_atomically() {
        let mut session = HarnessSession::new(IrScene::new("PathTest"));
        let path = make_test_node(1, "Spline", "Path3D");
        let id = path.id;
        session
            .execute(EditorCommand::InsertNode { node: path })
            .unwrap();

        let node0 = session.tree.active_scene.nodes.get(&id).unwrap().clone();
        let add_cmd = add_curve3d_point_command(&node0, [6.0, 2.5, -1.0]);
        session.execute(add_cmd).unwrap();

        let node1 = session.tree.active_scene.nodes.get(&id).unwrap().clone();
        let curve1 = read_curve3d_from_node(&node1);
        assert_eq!(curve1.point_count(), 4);

        let move_cmd =
            move_curve3d_handle_command(&node1, 3, CurveHandleKind::OutTangent, [1.5, 0.25, 0.0])
                .unwrap();
        session.execute(move_cmd).unwrap();

        let node2 = session.tree.active_scene.nodes.get(&id).unwrap().clone();
        let curve2 = read_curve3d_from_node(&node2);
        assert_eq!(curve2.points()[3].out_ctrl, [1.5, 0.25, 0.0]);

        // Undo reverts tangent edit atomically
        assert!(session.undo().unwrap());
        let node_undo = session.tree.active_scene.nodes.get(&id).unwrap();
        assert_eq!(
            read_curve3d_from_node(node_undo).points()[3].out_ctrl,
            [0.8, 0.0, 0.0]
        );
    }

    #[test]
    fn spatial_frustum_and_volume_gizmo_segments_cover_all_godot_gadgets() {
        let mut spot = make_test_node(1, "Spot", "SpotLight3D");
        spot.properties
            .insert("spot_range".into(), IrValue::F64(10.0));
        spot.properties
            .insert("spot_angle".into(), IrValue::F64(45.0));
        let spot_segs = compute_spatial_gizmo_segments(&spot);
        assert!(spot_segs.len() >= 32, "expected spot cone + rim circle");

        let probe = make_test_node(2, "Probe", "ReflectionProbe");
        assert!(compute_spatial_gizmo_segments(&probe).len() >= 44);

        let decal = make_test_node(3, "Decal", "Decal");
        assert_eq!(compute_spatial_gizmo_segments(&decal).len(), 15);

        let fog = make_test_node(4, "Fog", "FogVolume");
        assert!(compute_spatial_gizmo_segments(&fog).len() >= 72);
    }

    #[test]
    fn tween_and_fast_noise_previews_produce_expected_curves_and_rgba() {
        for tr in TweenTransitionPreset::ALL {
            for ez in TweenEasePreset::ALL {
                let start = evaluate_tween_unit(tr, ez, 0.0);
                let end = evaluate_tween_unit(tr, ez, 1.0);
                assert!(start.abs() < 1e-3, "{tr:?}/{ez:?} start={start}");
                assert!((end - 1.0).abs() < 1e-3, "{tr:?}/{ez:?} end={end}");
            }
        }

        let mut previews = InspectorPreviewState::default();
        previews.noise.noise_type = NoiseType::Cellular;
        let rgba = previews.refresh_noise_preview();
        assert_eq!(rgba.len(), 64 * 64 * 4);
    }

    #[test]
    fn headless_viewport_and_inspector_render_csg_path3d_lights_and_previews() {
        let mut app = ForeplayEditorApp::new("GizmoHeadlessTest");
        let classes = [
            ("Csg", "CSGBox3D"),
            ("Path", "Path3D"),
            ("Spot", "SpotLight3D"),
            ("Probe", "ReflectionProbe"),
            ("Decal", "Decal"),
            ("Fog", "FogVolume"),
        ];
        let mut last_id = None;
        for (idx, (name, cls)) in classes.into_iter().enumerate() {
            let mut node = make_test_node(idx as u32 + 10, name, cls);
            node.properties.insert(
                "position".into(),
                IrValue::Vec3([idx as f32 * 2.0, 0.5, 0.0]),
            );
            let id = node.id;
            app.execute_command(EditorCommand::InsertNode { node });
            last_id = Some(id);
        }
        app.selected_node = last_id;

        let ctx = egui::Context::default();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            crate::tabs::viewport_3d::show(&mut app, ui);
            crate::tabs::inspector::show_inspector(&mut app, ui);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
    }
}
