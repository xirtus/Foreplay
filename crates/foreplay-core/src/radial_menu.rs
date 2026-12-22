// SPDX-License-Identifier: MPL-2.0
//! Generic data-driven radial menu sector solver and nested wheel state (`foreplay-core`).
//!
//! Clean-room, deterministic radial wheel selection supporting:
//! - 2D analog stick or pointer delta sector resolution with deadzone and angular hysteresis.
//! - Seamless `0..2π` angular wrapping across the `0 / 2π` seam.
//! - Exact sector angle bounds for UI/editor rendering.
//! - Nested sub-wheel push/pop navigation stack (`open_wheel`, `push_subwheel`, `pop_wheel`, `close`).
//! - State-gated confirmation (`Enabled`, `Disabled`, `Cooldown`, `Locked`) and 120 Hz/dt cooldown ticking.

use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

/// Default radial deadzone radius below which directional input clears hover selection.
pub const DEFAULT_RADIAL_DEADZONE: f32 = 0.2;

/// Default angular hysteresis margin in radians preventing flicker near slice boundaries.
pub const DEFAULT_HYSTERESIS_RAD: f32 = 0.05;

/// Dense interned identifier for a radial menu slice.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct RadialSliceId(pub u32);

/// Dense interned identifier for a radial menu wheel.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct RadialWheelId(pub u32);

/// Availability state of a radial slice.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RadialSliceState {
    /// Slice is active and can be confirmed.
    Enabled,
    /// Slice is temporarily disabled and cannot be confirmed.
    Disabled,
    /// Slice is cooling down and becomes `Enabled` once `remaining_secs <= 0.0`.
    Cooldown {
        remaining_secs: f32,
        total_secs: f32,
    },
    /// Slice is permanently locked behind progression/prereqs and cannot be confirmed.
    Locked,
}

impl RadialSliceState {
    /// Returns `true` only when the slice is [`RadialSliceState::Enabled`].
    #[must_use]
    pub const fn is_selectable(self) -> bool {
        matches!(self, Self::Enabled)
    }

    /// Returns normalized remaining cooldown fraction in `0.0..=1.0` (`0.0` when not on cooldown).
    #[must_use]
    pub fn cooldown_fraction(self) -> f32 {
        match self {
            Self::Cooldown {
                remaining_secs,
                total_secs,
            } if total_secs.is_finite() && total_secs > 0.0 && remaining_secs.is_finite() => {
                (remaining_secs / total_secs).clamp(0.0, 1.0)
            }
            _ => 0.0,
        }
    }

    /// Advances cooldown by `dt_secs`, transitioning to [`RadialSliceState::Enabled`] at zero.
    pub fn tick_cooldown(&mut self, dt_secs: f32) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }
        if let Self::Cooldown {
            remaining_secs,
            total_secs,
        } = *self
        {
            let next = remaining_secs - dt_secs;
            if !next.is_finite() || next <= 0.0 {
                *self = Self::Enabled;
            } else {
                *self = Self::Cooldown {
                    remaining_secs: next,
                    total_secs,
                };
            }
        }
    }
}

/// Authored definition for a single slice inside a [`RadialWheelDef`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialSliceDef {
    /// Unique slice identifier returned upon confirmation.
    pub id: RadialSliceId,
    /// Display label or localization key.
    pub label: String,
    /// Interned icon identifier (`0` for none).
    pub icon_id: u32,
    /// Optional nested sub-wheel pushed when this slice is confirmed.
    pub sub_wheel: Option<RadialWheelId>,
    /// Current availability state of this slice.
    pub state: RadialSliceState,
}

/// Authored radial wheel definition containing ordered slices and a deadzone radius.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialWheelDef {
    /// Unique wheel identifier.
    pub id: RadialWheelId,
    /// Wheel title or localization key.
    pub title: String,
    /// Ordered slices arranged counter-clockwise starting from `0.0` rad (`+X` axis).
    pub slices: Vec<RadialSliceDef>,
    /// Input magnitude threshold below which stick/pointer input is treated as neutral.
    pub deadzone: f32,
}

impl RadialWheelDef {
    /// Creates a new wheel with [`DEFAULT_RADIAL_DEADZONE`].
    #[must_use]
    pub fn new(id: RadialWheelId, title: impl Into<String>, slices: Vec<RadialSliceDef>) -> Self {
        Self {
            id,
            title: title.into(),
            slices,
            deadzone: DEFAULT_RADIAL_DEADZONE,
        }
    }

    /// Returns the `[start_rad, end_rad)` angular bounds in `0..2π` for `slice_index`.
    #[must_use]
    pub fn slice_bounds(&self, slice_index: usize) -> Option<(f32, f32)> {
        slice_bounds_for_count(self.slices.len(), slice_index)
    }

    /// Returns the center angle in `[0, 2π)` for `slice_index`.
    #[must_use]
    pub fn slice_center_angle(&self, slice_index: usize) -> Option<f32> {
        let (start, end) = self.slice_bounds(slice_index)?;
        Some(normalize_angle(0.5 * (start + end)))
    }

    /// Advances cooldown timers on all slices inside this wheel by `dt_secs`.
    pub fn tick_cooldowns(&mut self, dt_secs: f32) {
        for slice in &mut self.slices {
            slice.state.tick_cooldown(dt_secs);
        }
    }
}

/// Normalizes an angle in radians deterministically into `[0.0, 2π)`.
#[must_use]
pub fn normalize_angle(angle_rad: f32) -> f32 {
    if !angle_rad.is_finite() {
        return 0.0;
    }
    let mut wrapped = angle_rad.rem_euclid(TAU);
    if wrapped >= TAU {
        wrapped -= TAU;
    }
    if wrapped < 0.0 {
        wrapped = 0.0;
    }
    wrapped
}

/// Wraps a signed angular difference deterministically into `[-π, π]`.
#[must_use]
pub fn wrap_signed_angle(delta_rad: f32) -> f32 {
    if !delta_rad.is_finite() {
        return 0.0;
    }
    let mut wrapped = (delta_rad + PI).rem_euclid(TAU) - PI;
    if wrapped <= -PI {
        wrapped += TAU;
    }
    wrapped
}

/// Returns the `(start_rad, end_rad)` bounds in `[0, 2π]` for `slice_index` out of `slice_count`.
#[must_use]
pub fn slice_bounds_for_count(slice_count: usize, slice_index: usize) -> Option<(f32, f32)> {
    if slice_count == 0 || slice_index >= slice_count {
        return None;
    }
    let width = TAU / (slice_count as f32);
    let start = (slice_index as f32) * width;
    let end = if slice_index + 1 == slice_count {
        TAU
    } else {
        ((slice_index + 1) as f32) * width
    };
    Some((start, end))
}

/// Resolves a normalized angle in `[0, 2π)` to a slice index, respecting angular hysteresis.
#[must_use]
pub fn resolve_sector_angle(
    angle_rad: f32,
    slice_count: usize,
    previous_index: Option<usize>,
    hysteresis_rad: f32,
) -> Option<usize> {
    if slice_count == 0 || !angle_rad.is_finite() {
        return None;
    }
    if slice_count == 1 {
        return Some(0);
    }

    let angle = normalize_angle(angle_rad);
    let sector_width = TAU / (slice_count as f32);
    let half_width = 0.5 * sector_width;
    let effective_hysteresis = if hysteresis_rad.is_finite() && hysteresis_rad > 0.0 {
        hysteresis_rad.min(half_width * 0.9)
    } else {
        0.0
    };

    if let Some(prev) = previous_index
        && prev < slice_count
        && effective_hysteresis > 0.0
    {
        let center = (prev as f32 + 0.5) * sector_width;
        let signed_offset = wrap_signed_angle(angle - center);
        if signed_offset.abs() <= half_width + effective_hysteresis {
            return Some(prev);
        }
    }

    let raw_index = (angle / sector_width).floor() as usize;
    Some(raw_index.min(slice_count - 1))
}

/// Stateful controller managing active radial wheel navigation, sector hysteresis, and sub-wheel stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialMenuController {
    wheels: BTreeMap<RadialWheelId, RadialWheelDef>,
    stack: Vec<RadialWheelId>,
    hovered_index: Option<usize>,
    hysteresis_rad: f32,
    last_angle_rad: Option<f32>,
}

impl Default for RadialMenuController {
    fn default() -> Self {
        Self::new()
    }
}

impl RadialMenuController {
    /// Creates an empty, closed radial menu controller with default angular hysteresis.
    #[must_use]
    pub fn new() -> Self {
        Self {
            wheels: BTreeMap::new(),
            stack: Vec::new(),
            hovered_index: None,
            hysteresis_rad: DEFAULT_HYSTERESIS_RAD,
            last_angle_rad: None,
        }
    }

    /// Configures angular hysteresis in radians (clamped to `>= 0.0`).
    #[must_use]
    pub fn with_hysteresis_rad(mut self, hysteresis_rad: f32) -> Self {
        self.set_hysteresis_rad(hysteresis_rad);
        self
    }

    /// Sets angular hysteresis in radians (clamped to `>= 0.0`).
    pub fn set_hysteresis_rad(&mut self, hysteresis_rad: f32) {
        self.hysteresis_rad = if hysteresis_rad.is_finite() {
            hysteresis_rad.max(0.0)
        } else {
            0.0
        };
    }

    /// Returns the configured angular hysteresis in radians.
    #[must_use]
    pub const fn hysteresis_rad(&self) -> f32 {
        self.hysteresis_rad
    }

    /// Registers or replaces a wheel definition in the controller catalog.
    pub fn register_wheel(&mut self, wheel: RadialWheelDef) {
        self.wheels.insert(wheel.id, wheel);
    }

    /// Looks up a registered wheel definition by ID.
    #[must_use]
    pub fn wheel(&self, id: RadialWheelId) -> Option<&RadialWheelDef> {
        self.wheels.get(&id)
    }

    /// Mutably accesses a registered wheel definition by ID.
    pub fn wheel_mut(&mut self, id: RadialWheelId) -> Option<&mut RadialWheelDef> {
        self.wheels.get_mut(&id)
    }

    /// Returns `true` while at least one wheel is open on the navigation stack.
    #[must_use]
    pub fn is_open(&self) -> bool {
        !self.stack.is_empty()
    }

    /// Returns the full wheel navigation stack from root (`[0]`) to active top.
    #[must_use]
    pub fn stack(&self) -> &[RadialWheelId] {
        &self.stack
    }

    /// Returns the currently active (top-of-stack) wheel ID, if open.
    #[must_use]
    pub fn active_wheel_id(&self) -> Option<RadialWheelId> {
        self.stack.last().copied()
    }

    /// Returns the currently active wheel definition, if open.
    #[must_use]
    pub fn active_wheel(&self) -> Option<&RadialWheelDef> {
        let id = self.active_wheel_id()?;
        self.wheels.get(&id)
    }

    /// Opens `wheel_id` as the root wheel, replacing any existing stack.
    /// Returns `false` if `wheel_id` is not registered.
    pub fn open_wheel(&mut self, wheel_id: RadialWheelId) -> bool {
        if !self.wheels.contains_key(&wheel_id) {
            return false;
        }
        self.stack.clear();
        self.stack.push(wheel_id);
        self.hovered_index = None;
        self.last_angle_rad = None;
        true
    }

    /// Pushes a nested sub-wheel onto the active stack.
    /// Returns `false` if the menu is closed or `wheel_id` is not registered.
    pub fn push_subwheel(&mut self, wheel_id: RadialWheelId) -> bool {
        if self.stack.is_empty() || !self.wheels.contains_key(&wheel_id) {
            return false;
        }
        self.stack.push(wheel_id);
        self.hovered_index = None;
        self.last_angle_rad = None;
        true
    }

    /// Pops the top wheel from the stack and returns it.
    /// Popping the root wheel leaves the menu closed.
    pub fn pop_wheel(&mut self) -> Option<RadialWheelId> {
        let popped = self.stack.pop()?;
        self.hovered_index = None;
        self.last_angle_rad = None;
        Some(popped)
    }

    /// Closes the radial menu, clearing the wheel stack and hover selection.
    pub fn close(&mut self) {
        self.stack.clear();
        self.hovered_index = None;
        self.last_angle_rad = None;
    }

    /// Returns the currently hovered slice index within the active wheel.
    #[must_use]
    pub const fn hovered_index(&self) -> Option<usize> {
        self.hovered_index
    }

    /// Returns the most recent normalized angle in `[0, 2π)` outside the deadzone.
    #[must_use]
    pub const fn last_angle_rad(&self) -> Option<f32> {
        self.last_angle_rad
    }

    /// Returns a reference to the currently hovered slice, if any.
    #[must_use]
    pub fn hovered_slice(&self) -> Option<&RadialSliceDef> {
        let idx = self.hovered_index?;
        self.active_wheel()?.slices.get(idx)
    }

    /// Updates hover selection from a 2D stick vector or pointer delta `(x, y)`.
    ///
    /// Uses deterministic `libm::hypotf` / `libm::atan2f`, deadzone gating, `0..2π` wrapping,
    /// and angular sector hysteresis. Returns the newly hovered [`RadialSliceId`], if any.
    pub fn update_input(&mut self, x: f32, y: f32) -> Option<RadialSliceId> {
        let wheel_id = self.active_wheel_id()?;
        let wheel = self.wheels.get(&wheel_id)?;

        if wheel.slices.is_empty() || !x.is_finite() || !y.is_finite() {
            self.hovered_index = None;
            self.last_angle_rad = None;
            return None;
        }

        let magnitude = libm::hypotf(x, y);
        let deadzone = if wheel.deadzone.is_finite() {
            wheel.deadzone.max(0.0)
        } else {
            0.0
        };

        if !magnitude.is_finite() || magnitude <= 0.0 || magnitude < deadzone {
            self.hovered_index = None;
            self.last_angle_rad = None;
            return None;
        }

        let angle = normalize_angle(libm::atan2f(y, x));
        let next_index = resolve_sector_angle(
            angle,
            wheel.slices.len(),
            self.hovered_index,
            self.hysteresis_rad,
        );

        self.last_angle_rad = Some(angle);
        self.hovered_index = next_index;
        next_index.and_then(|idx| wheel.slices.get(idx).map(|s| s.id))
    }

    /// Confirms the currently hovered slice.
    ///
    /// Rejects `Disabled`, `Cooldown`, and `Locked` slices cleanly by returning `None`.
    /// When an `Enabled` slice specifies a registered `sub_wheel`, pushes that sub-wheel
    /// onto the stack and returns `Some(slice.id)`.
    pub fn confirm_selection(&mut self) -> Option<RadialSliceId> {
        let wheel_id = self.active_wheel_id()?;
        let hovered_idx = self.hovered_index?;
        let slice = self.wheels.get(&wheel_id)?.slices.get(hovered_idx)?;

        if !slice.state.is_selectable() {
            return None;
        }

        let confirmed_id = slice.id;
        if let Some(sub_id) = slice.sub_wheel {
            let _ = self.push_subwheel(sub_id);
        }
        Some(confirmed_id)
    }

    /// Advances all slice cooldowns across registered wheels by `dt_secs`.
    pub fn tick_cooldowns(&mut self, dt_secs: f32) {
        for wheel in self.wheels.values_mut() {
            wheel.tick_cooldowns(dt_secs);
        }
    }

    /// Updates a specific slice's state inside `wheel_id`. Returns `false` if not found.
    pub fn set_slice_state(
        &mut self,
        wheel_id: RadialWheelId,
        slice_id: RadialSliceId,
        state: RadialSliceState,
    ) -> bool {
        let Some(wheel) = self.wheels.get_mut(&wheel_id) else {
            return false;
        };
        let Some(slice) = wheel.slices.iter_mut().find(|s| s.id == slice_id) else {
            return false;
        };
        slice.state = state;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt;

    fn sample_slice(id: u32, label: &str, state: RadialSliceState) -> RadialSliceDef {
        RadialSliceDef {
            id: RadialSliceId(id),
            label: label.to_owned(),
            icon_id: id * 10,
            sub_wheel: None,
            state,
        }
    }

    fn four_slice_wheel(id: u32, deadzone: f32) -> RadialWheelDef {
        RadialWheelDef {
            id: RadialWheelId(id),
            title: format!("Wheel {id}"),
            slices: vec![
                sample_slice(1, "East", RadialSliceState::Enabled),
                sample_slice(2, "North", RadialSliceState::Disabled),
                sample_slice(
                    3,
                    "West",
                    RadialSliceState::Cooldown {
                        remaining_secs: 1.5,
                        total_secs: 3.0,
                    },
                ),
                sample_slice(4, "South", RadialSliceState::Locked),
            ],
            deadzone,
        }
    }

    #[test]
    fn sector_bounds_and_angle_wrapping_are_exact() {
        let wheel = four_slice_wheel(1, 0.2);
        let q = TAU / 4.0;
        let b0 = wheel.slice_bounds(0).expect("slice 0 bounds");
        let b3 = wheel.slice_bounds(3).expect("slice 3 bounds");
        assert!((b0.0 - 0.0).abs() < 1e-6);
        assert!((b0.1 - q).abs() < 1e-6);
        assert!((b3.0 - 3.0 * q).abs() < 1e-6);
        assert!((b3.1 - TAU).abs() < 1e-6);
        assert!(wheel.slice_bounds(4).is_none());

        assert!((normalize_angle(-0.25) - (TAU - 0.25)).abs() < 1e-5);
        assert!((normalize_angle(TAU + 0.5) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn deadzone_clears_selection_and_rejects_zero_or_nan() {
        let mut ctrl = RadialMenuController::new();
        ctrl.register_wheel(four_slice_wheel(1, 0.25));
        assert!(ctrl.open_wheel(RadialWheelId(1)));

        // Inside deadzone
        assert_eq!(ctrl.update_input(0.1, 0.1), None);
        assert_eq!(ctrl.hovered_index(), None);

        // Zero vector
        assert_eq!(ctrl.update_input(0.0, 0.0), None);

        // NaN vector
        assert_eq!(ctrl.update_input(f32::NAN, 1.0), None);

        // Outside deadzone -> slice 0 (+X quadrant: [0, pi/2))
        assert_eq!(ctrl.update_input(0.8, 0.4), Some(RadialSliceId(1)));
        assert_eq!(ctrl.hovered_index(), Some(0));

        // Returning inside deadzone clears hover
        assert_eq!(ctrl.update_input(0.05, 0.05), None);
        assert_eq!(ctrl.hovered_index(), None);
    }

    #[test]
    fn hysteresis_prevents_boundary_flicker_across_seam() {
        let mut ctrl = RadialMenuController::new().with_hysteresis_rad(0.08);
        ctrl.register_wheel(four_slice_wheel(1, 0.1));
        assert!(ctrl.open_wheel(RadialWheelId(1)));

        // Select slice 0 near angle +0.2 rad
        let a0 = 0.2_f32;
        assert_eq!(
            ctrl.update_input(a0.cos(), a0.sin()),
            Some(RadialSliceId(1))
        );

        // Cross slightly past 0 / 2pi seam into slice 3 by 0.03 rad (< 0.08 hysteresis): stays on slice 0
        let a_near_seam = -0.03_f32;
        assert_eq!(
            ctrl.update_input(a_near_seam.cos(), a_near_seam.sin()),
            Some(RadialSliceId(1))
        );

        // Move past hysteresis threshold (-0.12 rad): switches cleanly to slice 3
        let a_past_seam = -0.12_f32;
        assert_eq!(
            ctrl.update_input(a_past_seam.cos(), a_past_seam.sin()),
            Some(RadialSliceId(4))
        );
        assert_eq!(ctrl.hovered_index(), Some(3));
    }

    #[test]
    fn confirm_rejects_disabled_cooldown_and_locked_and_recovers_after_tick() {
        let mut ctrl = RadialMenuController::new().with_hysteresis_rad(0.0);
        ctrl.register_wheel(four_slice_wheel(1, 0.1));
        assert!(ctrl.open_wheel(RadialWheelId(1)));

        // Slice 0: Enabled
        assert_eq!(ctrl.update_input(0.7, 0.7), Some(RadialSliceId(1)));
        assert_eq!(ctrl.confirm_selection(), Some(RadialSliceId(1)));

        // Slice 1: Disabled
        assert_eq!(ctrl.update_input(-0.7, 0.7), Some(RadialSliceId(2)));
        assert_eq!(ctrl.confirm_selection(), None);

        // Slice 2: Cooldown
        assert_eq!(ctrl.update_input(-0.7, -0.7), Some(RadialSliceId(3)));
        assert_eq!(ctrl.confirm_selection(), None);

        // Slice 3: Locked
        assert_eq!(ctrl.update_input(0.7, -0.7), Some(RadialSliceId(4)));
        assert_eq!(ctrl.confirm_selection(), None);

        // Tick cooldown partially -> still rejected
        ctrl.tick_cooldowns(1.0);
        assert_eq!(ctrl.update_input(-0.7, -0.7), Some(RadialSliceId(3)));
        assert_eq!(ctrl.confirm_selection(), None);

        // Tick remaining cooldown -> transitions to Enabled and succeeds
        ctrl.tick_cooldowns(0.6);
        assert_eq!(ctrl.confirm_selection(), Some(RadialSliceId(3)));
    }

    #[test]
    fn nested_subwheel_push_pop_and_close() {
        let mut ctrl = RadialMenuController::new().with_hysteresis_rad(0.0);
        let root = RadialWheelDef {
            id: RadialWheelId(1),
            title: "Root".to_owned(),
            slices: vec![
                RadialSliceDef {
                    id: RadialSliceId(10),
                    label: "Weapons".to_owned(),
                    icon_id: 1,
                    sub_wheel: Some(RadialWheelId(2)),
                    state: RadialSliceState::Enabled,
                },
                RadialSliceDef {
                    id: RadialSliceId(11),
                    label: "Blocked Sub".to_owned(),
                    icon_id: 2,
                    sub_wheel: Some(RadialWheelId(2)),
                    state: RadialSliceState::Locked,
                },
            ],
            deadzone: 0.1,
        };
        let sub = RadialWheelDef {
            id: RadialWheelId(2),
            title: "Weapons".to_owned(),
            slices: vec![sample_slice(20, "Bow", RadialSliceState::Enabled)],
            deadzone: 0.1,
        };

        ctrl.register_wheel(root);
        ctrl.register_wheel(sub);

        assert!(!ctrl.push_subwheel(RadialWheelId(2)));
        assert!(ctrl.open_wheel(RadialWheelId(1)));
        assert_eq!(ctrl.stack(), &[RadialWheelId(1)]);

        // Locked slice with sub_wheel must NOT push subwheel
        assert_eq!(ctrl.update_input(0.0, -1.0), Some(RadialSliceId(11)));
        assert_eq!(ctrl.confirm_selection(), None);
        assert_eq!(ctrl.stack(), &[RadialWheelId(1)]);

        // Enabled slice with sub_wheel pushes subwheel automatically on confirm
        assert_eq!(ctrl.update_input(0.0, 1.0), Some(RadialSliceId(10)));
        assert_eq!(ctrl.confirm_selection(), Some(RadialSliceId(10)));
        assert_eq!(ctrl.stack(), &[RadialWheelId(1), RadialWheelId(2)]);
        assert_eq!(ctrl.hovered_index(), None);

        // Confirm inside sub-wheel
        assert_eq!(ctrl.update_input(1.0, 0.0), Some(RadialSliceId(20)));
        assert_eq!(ctrl.confirm_selection(), Some(RadialSliceId(20)));

        // Pop back to root
        assert_eq!(ctrl.pop_wheel(), Some(RadialWheelId(2)));
        assert_eq!(ctrl.stack(), &[RadialWheelId(1)]);
        assert!(ctrl.is_open());

        // Close clears stack
        ctrl.close();
        assert!(!ctrl.is_open());
        assert_eq!(ctrl.active_wheel_id(), None);
    }

    #[test]
    fn determinism_identical_inputs_yield_identical_state() {
        let build = || {
            let mut c = RadialMenuController::new();
            c.register_wheel(four_slice_wheel(1, 0.15));
            c.open_wheel(RadialWheelId(1));
            c
        };
        let mut a = build();
        let mut b = build();

        let inputs = [
            (0.05, 0.05),
            (0.8, 0.2),
            (0.9, -0.02),
            (-0.6, 0.7),
            (-0.8, -0.5),
            (0.4, -0.9),
        ];
        for (x, y) in inputs {
            assert_eq!(a.update_input(x, y), b.update_input(x, y));
            assert_eq!(a.confirm_selection(), b.confirm_selection());
            a.tick_cooldowns(0.4);
            b.tick_cooldowns(0.4);
        }
        assert_eq!(a, b);
    }

    // Minimal in-memory serde token tape so Serialize/Deserialize round-trips are verified
    // without requiring external serde_json dev-dependencies in foreplay-core.
    #[derive(Debug, Clone, PartialEq)]
    enum Token {
        Bool(bool),
        U32(u32),
        U64(u64),
        F32(f32),
        Str(String),
        Some,
        None,
        SeqStart(usize),
        SeqEnd,
        MapStart(usize),
        MapEnd,
        Variant { idx: u32, name: &'static str },
        StructEnd,
    }

    #[derive(Debug)]
    struct TapeError(String);

    impl fmt::Display for TapeError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str(&self.0)
        }
    }

    impl std::error::Error for TapeError {}

    impl serde::ser::Error for TapeError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    impl serde::de::Error for TapeError {
        fn custom<T: fmt::Display>(msg: T) -> Self {
            Self(msg.to_string())
        }
    }

    struct TapeSerializer {
        tokens: Vec<Token>,
    }

    impl TapeSerializer {
        fn to_tokens<T: Serialize>(value: &T) -> Vec<Token> {
            let mut ser = Self { tokens: Vec::new() };
            value.serialize(&mut ser).expect("serialize to token tape");
            ser.tokens
        }
    }

    impl serde::Serializer for &mut TapeSerializer {
        type Ok = ();
        type Error = TapeError;
        type SerializeSeq = Self;
        type SerializeTuple = Self;
        type SerializeTupleStruct = Self;
        type SerializeTupleVariant = Self;
        type SerializeMap = Self;
        type SerializeStruct = Self;
        type SerializeStructVariant = Self;

        fn serialize_bool(self, v: bool) -> Result<(), Self::Error> {
            self.tokens.push(Token::Bool(v));
            Ok(())
        }
        fn serialize_i8(self, _v: i8) -> Result<(), Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn serialize_i16(self, _v: i16) -> Result<(), Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn serialize_i32(self, _v: i32) -> Result<(), Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn serialize_i64(self, _v: i64) -> Result<(), Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn serialize_u8(self, v: u8) -> Result<(), Self::Error> {
            self.tokens.push(Token::U32(u32::from(v)));
            Ok(())
        }
        fn serialize_u16(self, v: u16) -> Result<(), Self::Error> {
            self.tokens.push(Token::U32(u32::from(v)));
            Ok(())
        }
        fn serialize_u32(self, v: u32) -> Result<(), Self::Error> {
            self.tokens.push(Token::U32(v));
            Ok(())
        }
        fn serialize_u64(self, v: u64) -> Result<(), Self::Error> {
            self.tokens.push(Token::U64(v));
            Ok(())
        }
        fn serialize_f32(self, v: f32) -> Result<(), Self::Error> {
            self.tokens.push(Token::F32(v));
            Ok(())
        }
        fn serialize_f64(self, _v: f64) -> Result<(), Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn serialize_char(self, _v: char) -> Result<(), Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn serialize_str(self, v: &str) -> Result<(), Self::Error> {
            self.tokens.push(Token::Str(v.to_owned()));
            Ok(())
        }
        fn serialize_bytes(self, _v: &[u8]) -> Result<(), Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn serialize_none(self) -> Result<(), Self::Error> {
            self.tokens.push(Token::None);
            Ok(())
        }
        fn serialize_some<T: ?Sized + Serialize>(self, v: &T) -> Result<(), Self::Error> {
            self.tokens.push(Token::Some);
            v.serialize(self)
        }
        fn serialize_unit(self) -> Result<(), Self::Error> {
            Ok(())
        }
        fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Self::Error> {
            Ok(())
        }
        fn serialize_unit_variant(
            self,
            _name: &'static str,
            variant_index: u32,
            variant: &'static str,
        ) -> Result<(), Self::Error> {
            self.tokens.push(Token::Variant {
                idx: variant_index,
                name: variant,
            });
            Ok(())
        }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            value: &T,
        ) -> Result<(), Self::Error> {
            value.serialize(self)
        }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(
            self,
            _name: &'static str,
            variant_index: u32,
            variant: &'static str,
            value: &T,
        ) -> Result<(), Self::Error> {
            self.tokens.push(Token::Variant {
                idx: variant_index,
                name: variant,
            });
            value.serialize(self)
        }
        fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
            self.tokens.push(Token::SeqStart(len.unwrap_or(0)));
            Ok(self)
        }
        fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
            self.tokens.push(Token::SeqStart(len));
            Ok(self)
        }
        fn serialize_tuple_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<Self::SerializeTupleStruct, Self::Error> {
            self.tokens.push(Token::SeqStart(len));
            Ok(self)
        }
        fn serialize_tuple_variant(
            self,
            _name: &'static str,
            variant_index: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<Self::SerializeTupleVariant, Self::Error> {
            self.tokens.push(Token::Variant {
                idx: variant_index,
                name: variant,
            });
            self.tokens.push(Token::SeqStart(len));
            Ok(self)
        }
        fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
            self.tokens.push(Token::MapStart(len.unwrap_or(0)));
            Ok(self)
        }
        fn serialize_struct(
            self,
            _name: &'static str,
            len: usize,
        ) -> Result<Self::SerializeStruct, Self::Error> {
            self.tokens.push(Token::SeqStart(len));
            Ok(self)
        }
        fn serialize_struct_variant(
            self,
            _name: &'static str,
            variant_index: u32,
            variant: &'static str,
            len: usize,
        ) -> Result<Self::SerializeStructVariant, Self::Error> {
            self.tokens.push(Token::Variant {
                idx: variant_index,
                name: variant,
            });
            self.tokens.push(Token::SeqStart(len));
            Ok(self)
        }
    }

    impl serde::ser::SerializeSeq for &mut TapeSerializer {
        type Ok = ();
        type Error = TapeError;
        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), Self::Error> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), Self::Error> {
            self.tokens.push(Token::SeqEnd);
            Ok(())
        }
    }

    impl serde::ser::SerializeTuple for &mut TapeSerializer {
        type Ok = ();
        type Error = TapeError;
        fn serialize_element<T: ?Sized + Serialize>(
            &mut self,
            value: &T,
        ) -> Result<(), Self::Error> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), Self::Error> {
            self.tokens.push(Token::SeqEnd);
            Ok(())
        }
    }

    impl serde::ser::SerializeTupleStruct for &mut TapeSerializer {
        type Ok = ();
        type Error = TapeError;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), Self::Error> {
            self.tokens.push(Token::SeqEnd);
            Ok(())
        }
    }

    impl serde::ser::SerializeTupleVariant for &mut TapeSerializer {
        type Ok = ();
        type Error = TapeError;
        fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), Self::Error> {
            self.tokens.push(Token::SeqEnd);
            Ok(())
        }
    }

    impl serde::ser::SerializeMap for &mut TapeSerializer {
        type Ok = ();
        type Error = TapeError;
        fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Self::Error> {
            key.serialize(&mut **self)
        }
        fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), Self::Error> {
            self.tokens.push(Token::MapEnd);
            Ok(())
        }
    }

    impl serde::ser::SerializeStruct for &mut TapeSerializer {
        type Ok = ();
        type Error = TapeError;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            _key: &'static str,
            value: &T,
        ) -> Result<(), Self::Error> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), Self::Error> {
            self.tokens.push(Token::StructEnd);
            Ok(())
        }
    }

    impl serde::ser::SerializeStructVariant for &mut TapeSerializer {
        type Ok = ();
        type Error = TapeError;
        fn serialize_field<T: ?Sized + Serialize>(
            &mut self,
            _key: &'static str,
            value: &T,
        ) -> Result<(), Self::Error> {
            value.serialize(&mut **self)
        }
        fn end(self) -> Result<(), Self::Error> {
            self.tokens.push(Token::StructEnd);
            Ok(())
        }
    }

    struct TapeDeserializer<'a> {
        tokens: &'a [Token],
        pos: usize,
    }

    impl<'a> TapeDeserializer<'a> {
        fn from_tokens<T: Deserialize<'a>>(tokens: &'a [Token]) -> T {
            let mut de = Self { tokens, pos: 0 };
            T::deserialize(&mut de).expect("deserialize from token tape")
        }

        fn next(&mut self) -> Result<&'a Token, TapeError> {
            let tok = self
                .tokens
                .get(self.pos)
                .ok_or_else(|| TapeError("unexpected EOF".into()))?;
            self.pos += 1;
            Ok(tok)
        }

        fn peek(&self) -> Option<&'a Token> {
            self.tokens.get(self.pos)
        }
    }

    impl<'de> serde::Deserializer<'de> for &mut TapeDeserializer<'de> {
        type Error = TapeError;

        fn deserialize_any<V: serde::de::Visitor<'de>>(
            self,
            _visitor: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("deserialize_any unsupported".into()))
        }
        fn deserialize_bool<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.next()? {
                Token::Bool(v) => visitor.visit_bool(*v),
                other => Err(TapeError(format!("expected bool, got {other:?}"))),
            }
        }
        fn deserialize_i8<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_i16<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_i32<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_i64<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_u8<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_u16<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_u32<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.next()? {
                Token::U32(v) => visitor.visit_u32(*v),
                other => Err(TapeError(format!("expected u32, got {other:?}"))),
            }
        }
        fn deserialize_u64<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.next()? {
                Token::U64(v) => visitor.visit_u64(*v),
                other => Err(TapeError(format!("expected u64, got {other:?}"))),
            }
        }
        fn deserialize_f32<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.next()? {
                Token::F32(v) => visitor.visit_f32(*v),
                other => Err(TapeError(format!("expected f32, got {other:?}"))),
            }
        }
        fn deserialize_f64<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_char<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_str<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.next()? {
                Token::Str(s) => visitor.visit_borrowed_str(s),
                other => Err(TapeError(format!("expected str, got {other:?}"))),
            }
        }
        fn deserialize_string<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            self.deserialize_str(visitor)
        }
        fn deserialize_bytes<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_byte_buf<V: serde::de::Visitor<'de>>(
            self,
            _v: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("unsupported".into()))
        }
        fn deserialize_option<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.next()? {
                Token::None => visitor.visit_none(),
                Token::Some => visitor.visit_some(self),
                other => Err(TapeError(format!("expected Option, got {other:?}"))),
            }
        }
        fn deserialize_unit<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            visitor.visit_unit()
        }
        fn deserialize_unit_struct<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            visitor.visit_unit()
        }
        fn deserialize_newtype_struct<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            visitor.visit_newtype_struct(self)
        }
        fn deserialize_seq<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.next()? {
                Token::SeqStart(_) => {
                    let val = visitor.visit_seq(&mut *self)?;
                    match self.next()? {
                        Token::SeqEnd | Token::StructEnd => Ok(val),
                        other => Err(TapeError(format!("expected SeqEnd, got {other:?}"))),
                    }
                }
                other => Err(TapeError(format!("expected SeqStart, got {other:?}"))),
            }
        }
        fn deserialize_tuple<V: serde::de::Visitor<'de>>(
            self,
            _len: usize,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            self.deserialize_seq(visitor)
        }
        fn deserialize_tuple_struct<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            _len: usize,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            self.deserialize_seq(visitor)
        }
        fn deserialize_map<V: serde::de::Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            match self.next()? {
                Token::MapStart(_) => {
                    let val = visitor.visit_map(&mut *self)?;
                    match self.next()? {
                        Token::MapEnd => Ok(val),
                        other => Err(TapeError(format!("expected MapEnd, got {other:?}"))),
                    }
                }
                other => Err(TapeError(format!("expected MapStart, got {other:?}"))),
            }
        }
        fn deserialize_struct<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            _fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            self.deserialize_seq(visitor)
        }
        fn deserialize_enum<V: serde::de::Visitor<'de>>(
            self,
            _name: &'static str,
            _variants: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            visitor.visit_enum(self)
        }
        fn deserialize_identifier<V: serde::de::Visitor<'de>>(
            self,
            _visitor: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("identifier unsupported".into()))
        }
        fn deserialize_ignored_any<V: serde::de::Visitor<'de>>(
            self,
            _visitor: V,
        ) -> Result<V::Value, Self::Error> {
            Err(TapeError("ignored unsupported".into()))
        }
    }

    impl<'de> serde::de::SeqAccess<'de> for &mut TapeDeserializer<'de> {
        type Error = TapeError;
        fn next_element_seed<T: serde::de::DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            if matches!(self.peek(), Some(Token::SeqEnd | Token::StructEnd)) {
                return Ok(None);
            }
            seed.deserialize(&mut **self).map(Some)
        }
    }

    impl<'de> serde::de::MapAccess<'de> for &mut TapeDeserializer<'de> {
        type Error = TapeError;
        fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            if matches!(self.peek(), Some(Token::MapEnd)) {
                return Ok(None);
            }
            seed.deserialize(&mut **self).map(Some)
        }
        fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            seed.deserialize(&mut **self)
        }
    }

    impl<'de> serde::de::EnumAccess<'de> for &mut TapeDeserializer<'de> {
        type Error = TapeError;
        type Variant = Self;
        fn variant_seed<V: serde::de::DeserializeSeed<'de>>(
            self,
            seed: V,
        ) -> Result<(V::Value, Self::Variant), Self::Error> {
            match self.next()? {
                Token::Variant { idx, .. } => {
                    let de = serde::de::IntoDeserializer::<TapeError>::into_deserializer(*idx);
                    let val = seed.deserialize(de)?;
                    Ok((val, self))
                }
                other => Err(TapeError(format!("expected Variant, got {other:?}"))),
            }
        }
    }

    impl<'de> serde::de::VariantAccess<'de> for &mut TapeDeserializer<'de> {
        type Error = TapeError;
        fn unit_variant(self) -> Result<(), Self::Error> {
            Ok(())
        }
        fn newtype_variant_seed<T: serde::de::DeserializeSeed<'de>>(
            self,
            seed: T,
        ) -> Result<T::Value, Self::Error> {
            seed.deserialize(self)
        }
        fn tuple_variant<V: serde::de::Visitor<'de>>(
            self,
            _len: usize,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            serde::Deserializer::deserialize_seq(self, visitor)
        }
        fn struct_variant<V: serde::de::Visitor<'de>>(
            self,
            _fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            serde::Deserializer::deserialize_seq(self, visitor)
        }
    }

    #[test]
    fn serde_round_trip_preserves_controller_and_wheels() {
        let mut ctrl = RadialMenuController::new().with_hysteresis_rad(0.06);
        ctrl.register_wheel(four_slice_wheel(1, 0.2));
        ctrl.register_wheel(four_slice_wheel(2, 0.15));
        assert!(ctrl.open_wheel(RadialWheelId(1)));
        assert_eq!(ctrl.update_input(0.9, 0.1), Some(RadialSliceId(1)));
        assert!(ctrl.push_subwheel(RadialWheelId(2)));
        assert_eq!(ctrl.update_input(-0.8, 0.8), Some(RadialSliceId(2)));

        let tokens = TapeSerializer::to_tokens(&ctrl);
        let restored: RadialMenuController = TapeDeserializer::from_tokens(&tokens);
        assert_eq!(ctrl, restored);
    }
}
