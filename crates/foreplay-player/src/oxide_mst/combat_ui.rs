// SPDX-License-Identifier: MPL-2.0
//! Full Creature Combat Bridge & Survival UI for **Oxide**.
//!
//! Pure-Rust (`#![forbid(unsafe_code)]`, `MPL-2.0`) survival interface and combat state bridge
//! designed for clean integration with `oxide_mst` and `egui 0.36`:
//!
//! 1. **Jigsaw Inventory (`JigsawGrid`, `JigsawItem`)**: `6×6` spatial inventory grid
//!    supporting multi-cell items (`1x1`, `1x2`, `2x2`, `2x3`, `3x1`), `R` key rotation,
//!    drag-or-click placement, atomic swap, auto-pack, and `egui` rendering.
//! 2. **Radial Building Wheel (`RadialBuildWheel`, `BuildCategory`)**: 8-sector radial wheel
//!    (`Foundation`, `Wall`, `Doorway`, `Floor/Ceiling`, `Stairs`, `Roof`, `Workbench`,
//!    `Campfire`) with hover/angle selection and `egui` painter rendering.
//! 3. **Fishing, Farming & Multiplayer Lobby (`FishingMinigame`, `FarmPlotState`,
//!    `LobbyPanelState`)**: tension-bar fishing minigame, crop growth/moisture/UV status cards,
//!    and `"Oxide Network"` multiplayer host / direct-join panel.
//! 4. **Creature Combat & Status Bridge (`CombatStatusState`, `ElementalStatus`)**:
//!    `0.22 s` perfect parry -> creature stagger, `0.35 s` dodge roll i-frames, cone target
//!    lock, and discrete elemental status ticks (`Burn`, `Frost`, `Shock`, `Poison`) plus
//!    `egui` combat/status/lobby rendering.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::f32::consts::{FRAC_PI_2, TAU};

use egui::{
    Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, pos2, vec2,
};
use oxide_mst::abilities::{TargetCandidate, TargetLockState};
use oxide_mst::data::FishBehavior;
use oxide_mst::farming::{
    FERTILIZER_ADD, FERTILIZER_INTERVAL_MULT, FarmPlot, GROWING_INTERVAL_S, HEAVY_RAIN_INTENSITY,
    MAX_STORAGE, PlotSize, WATER_ADD,
};
use oxide_mst::fishing::{
    CATCH_AREA_SIZE, CATCH_SPEED, FISH_SIZE, HookedMinigameState, REEL_IN_SPEED, START_PROGRESS,
    WIDGET_SIZE, calculate_fish_acceleration, roll_fish_quality,
};
use oxide_mst::inventory::{DEFAULT_PLAYER_MAX_WEIGHT, JigsawContainer};
use oxide_mst::{DeterministicRng, MstRegistry, PersistentActorId, QualityTier};
use serde::{Deserialize, Serialize};
use thiserror::Error;

// ============================================================================
// Shared Oxide UI Theme Tokens
// ============================================================================

const OXIDE_BG_PANEL: Color32 = Color32::from_rgba_premultiplied(12, 15, 19, 232);
const OXIDE_BG_SURFACE: Color32 = Color32::from_rgba_premultiplied(18, 23, 29, 238);
const OXIDE_BG_CELL: Color32 = Color32::from_rgba_premultiplied(24, 30, 38, 240);
const OXIDE_BG_CELL_HOVER: Color32 = Color32::from_rgba_premultiplied(36, 48, 56, 244);
const OXIDE_BORDER_MUTED: Color32 = Color32::from_rgb(56, 76, 74);
const OXIDE_ACCENT_EMERALD: Color32 = Color32::from_rgb(72, 192, 148);
const OXIDE_ACCENT_BRIGHT: Color32 = Color32::from_rgb(92, 212, 162);
const OXIDE_ACCENT_AMBER: Color32 = Color32::from_rgb(245, 210, 128);
const OXIDE_ACCENT_CRIMSON: Color32 = Color32::from_rgb(220, 74, 68);
const OXIDE_ACCENT_SKY: Color32 = Color32::from_rgb(86, 184, 232);
const OXIDE_TEXT_PRIMARY: Color32 = Color32::from_rgb(242, 240, 232);
const OXIDE_TEXT_MUTED: Color32 = Color32::from_rgb(168, 178, 176);

fn oxide_panel_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(OXIDE_BG_PANEL)
        .stroke(Stroke::new(1.5, OXIDE_ACCENT_EMERALD))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::same(14))
}

fn quality_accent(quality: QualityTier) -> Color32 {
    match quality {
        QualityTier::Bronze => Color32::from_rgb(176, 124, 82),
        QualityTier::Silver => Color32::from_rgb(184, 206, 222),
        QualityTier::Gold => Color32::from_rgb(245, 204, 96),
    }
}

const fn quality_label(quality: QualityTier) -> &'static str {
    match quality {
        QualityTier::Bronze => "Bronze",
        QualityTier::Silver => "Silver",
        QualityTier::Gold => "Gold",
    }
}

// ============================================================================
// 1. 6×6 Jigsaw Spatial Inventory
// ============================================================================

/// Default column count for the Oxide backpack grid (`6`).
pub const JIGSAW_GRID_COLS: u8 = 6;
/// Default row count for the Oxide backpack grid (`6`).
pub const JIGSAW_GRID_ROWS: u8 = 6;
/// Default weight capacity in kilograms (`250.0 kg`).
pub const JIGSAW_DEFAULT_MAX_WEIGHT_KG: f32 = DEFAULT_PLAYER_MAX_WEIGHT;

/// Canonical multi-cell footprint presets supported by [`JigsawGrid`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JigsawSize {
    Cell1x1,
    Cell1x2,
    Cell2x2,
    Cell2x3,
    Cell3x1,
    Custom(u8, u8),
}

impl JigsawSize {
    /// Returns `(width, height)` in grid cells, clamping dimensions to `>= 1`.
    #[must_use]
    pub const fn dims(self) -> (u8, u8) {
        match self {
            Self::Cell1x1 => (1, 1),
            Self::Cell1x2 => (1, 2),
            Self::Cell2x2 => (2, 2),
            Self::Cell2x3 => (2, 3),
            Self::Cell3x1 => (3, 1),
            Self::Custom(w, h) => (if w == 0 { 1 } else { w }, if h == 0 { 1 } else { h }),
        }
    }
}

/// Errors emitted by [`JigsawGrid`] placement, rotation, or capacity checks.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum JigsawError {
    #[error("placement ({x}, {y}) with size {w}x{h} exceeds {cols}x{rows} jigsaw bounds")]
    OutOfBounds {
        x: u8,
        y: u8,
        w: u8,
        h: u8,
        cols: u8,
        rows: u8,
    },
    #[error("cell ({x}, {y}) overlaps item uid {blocker_uid}")]
    Overlap { x: u8, y: u8, blocker_uid: u64 },
    #[error("jigsaw item uid {0} not found")]
    ItemNotFound(u64),
    #[error("invalid zero-sized jigsaw footprint")]
    InvalidDimensions,
    #[error("no available space in {cols}x{rows} jigsaw grid")]
    NoSpace { cols: u8, rows: u8 },
    #[error("inventory weight capacity exceeded")]
    Overweight,
}

/// Single placed item entry inside a [`JigsawGrid`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JigsawItem {
    pub uid: u64,
    pub row_name: String,
    pub label: String,
    pub base_w: u8,
    pub base_h: u8,
    pub x: u8,
    pub y: u8,
    pub rotated: bool,
    pub quantity: u32,
    pub max_stack: u32,
    pub weight_kg: f32,
    pub quality: QualityTier,
}

impl JigsawItem {
    /// Construct a new item with explicit `(base_w, base_h)` footprint.
    #[must_use]
    pub fn new(
        uid: u64,
        row_name: impl Into<String>,
        label: impl Into<String>,
        base_w: u8,
        base_h: u8,
    ) -> Self {
        Self {
            uid,
            row_name: row_name.into(),
            label: label.into(),
            base_w: base_w.max(1),
            base_h: base_h.max(1),
            x: 0,
            y: 0,
            rotated: false,
            quantity: 1,
            max_stack: 1,
            weight_kg: 1.0,
            quality: QualityTier::Bronze,
        }
    }

    /// Construct a new item from a canonical [`JigsawSize`] preset.
    #[must_use]
    pub fn from_size(
        uid: u64,
        row_name: impl Into<String>,
        label: impl Into<String>,
        size: JigsawSize,
    ) -> Self {
        let (w, h) = size.dims();
        Self::new(uid, row_name, label, w, h)
    }

    /// Configure quantity and stack cap.
    #[must_use]
    pub fn with_quantity(mut self, quantity: u32, max_stack: u32) -> Self {
        let cap = max_stack.max(1);
        self.max_stack = cap;
        self.quantity = quantity.clamp(1, cap);
        self
    }

    /// Configure per-unit weight in kilograms.
    #[must_use]
    pub fn with_weight(mut self, weight_kg: f32) -> Self {
        self.weight_kg = weight_kg.max(0.0);
        self
    }

    /// Configure item quality tier.
    #[must_use]
    pub const fn with_quality(mut self, quality: QualityTier) -> Self {
        self.quality = quality;
        self
    }

    /// Active `(width, height)` footprint in grid cells taking [`Self::rotated`] into account.
    #[inline]
    #[must_use]
    pub const fn effective_dims(&self) -> (u8, u8) {
        if self.rotated {
            (self.base_h, self.base_w)
        } else {
            (self.base_w, self.base_h)
        }
    }

    /// True if this item occupies grid coordinate `(cx, cy)`.
    #[inline]
    #[must_use]
    pub const fn occupies(&self, cx: u8, cy: u8) -> bool {
        let (w, h) = self.effective_dims();
        cx >= self.x
            && cx < self.x.saturating_add(w)
            && cy >= self.y
            && cy < self.y.saturating_add(h)
    }
}

/// Interactive drag-or-click relocation state for [`JigsawGrid`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct JigsawDragState {
    pub held_uid: Option<u64>,
    pub preview_rotated: bool,
    pub origin_x: u8,
    pub origin_y: u8,
    pub origin_rotated: bool,
    pub hover_cell: Option<(u8, u8)>,
}

/// Interaction output returned by [`JigsawGrid::ui`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JigsawUiResponse {
    pub changed: bool,
    pub packed: bool,
    pub rotated_uid: Option<u64>,
    pub moved_uid: Option<u64>,
    pub selected_uid: Option<u64>,
}

/// `6×6` spatial inventory grid with rotation, drag/click move, atomic swap, and auto-pack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JigsawGrid {
    pub cols: u8,
    pub rows: u8,
    pub max_weight_kg: f32,
    pub items: Vec<JigsawItem>,
    pub drag: JigsawDragState,
    pub selected_uid: Option<u64>,
    pub hover_uid: Option<u64>,
    next_uid: u64,
}

impl Default for JigsawGrid {
    fn default() -> Self {
        Self::new_6x6()
    }
}

impl JigsawGrid {
    /// Construct an empty canonical `6×6` Oxide spatial inventory grid.
    #[must_use]
    pub fn new_6x6() -> Self {
        Self::with_dimensions(JIGSAW_GRID_COLS, JIGSAW_GRID_ROWS)
    }

    /// Construct an empty spatial grid with custom `(cols, rows)` dimensions.
    #[must_use]
    pub fn with_dimensions(cols: u8, rows: u8) -> Self {
        Self {
            cols: cols.max(1),
            rows: rows.max(1),
            max_weight_kg: JIGSAW_DEFAULT_MAX_WEIGHT_KG,
            items: Vec::new(),
            drag: JigsawDragState::default(),
            selected_uid: None,
            hover_uid: None,
            next_uid: 1,
        }
    }

    /// Allocate a monotonically increasing unique item UID.
    pub fn allocate_uid(&mut self) -> u64 {
        let max_existing = self.items.iter().map(|i| i.uid).max().unwrap_or(0);
        if self.next_uid <= max_existing {
            self.next_uid = max_existing.saturating_add(1);
        }
        let uid = self.next_uid;
        self.next_uid = self.next_uid.saturating_add(1);
        uid
    }

    /// Total carried weight in kilograms across all stacked units.
    #[must_use]
    pub fn total_weight_kg(&self) -> f32 {
        self.items
            .iter()
            .map(|i| i.weight_kg * i.quantity as f32)
            .sum()
    }

    /// True if a `w×h` rectangle fits at `(x, y)` without leaving bounds or overlapping others.
    #[must_use]
    pub fn fits_at(&self, x: u8, y: u8, w: u8, h: u8, ignore_uid: Option<u64>) -> bool {
        self.check_placement(x, y, w, h, ignore_uid).is_ok()
    }

    /// Detailed placement validation returning [`JigsawError::OutOfBounds`] or [`JigsawError::Overlap`].
    pub fn check_placement(
        &self,
        x: u8,
        y: u8,
        w: u8,
        h: u8,
        ignore_uid: Option<u64>,
    ) -> Result<(), JigsawError> {
        Self::check_slice(&self.items, self.cols, self.rows, x, y, w, h, ignore_uid)
    }

    #[allow(clippy::too_many_arguments)]
    fn check_slice(
        items: &[JigsawItem],
        cols: u8,
        rows: u8,
        x: u8,
        y: u8,
        w: u8,
        h: u8,
        ignore_uid: Option<u64>,
    ) -> Result<(), JigsawError> {
        if w == 0 || h == 0 {
            return Err(JigsawError::InvalidDimensions);
        }
        let x1 = u16::from(x) + u16::from(w);
        let y1 = u16::from(y) + u16::from(h);
        if x1 > u16::from(cols) || y1 > u16::from(rows) {
            return Err(JigsawError::OutOfBounds {
                x,
                y,
                w,
                h,
                cols,
                rows,
            });
        }
        for existing in items {
            if ignore_uid == Some(existing.uid) {
                continue;
            }
            let (ew, eh) = existing.effective_dims();
            let ex0 = u16::from(existing.x);
            let ey0 = u16::from(existing.y);
            let ex1 = ex0 + u16::from(ew);
            let ey1 = ey0 + u16::from(eh);
            if u16::from(x) < ex1 && ex0 < x1 && u16::from(y) < ey1 && ey0 < y1 {
                let ox = x.max(existing.x);
                let oy = y.max(existing.y);
                return Err(JigsawError::Overlap {
                    x: ox,
                    y: oy,
                    blocker_uid: existing.uid,
                });
            }
        }
        Ok(())
    }

    /// Place an item explicitly at `(x, y)` with orientation `rotated`.
    pub fn place_item_at(
        &mut self,
        mut item: JigsawItem,
        x: u8,
        y: u8,
        rotated: bool,
    ) -> Result<u64, JigsawError> {
        if item.uid == 0 || self.items.iter().any(|existing| existing.uid == item.uid) {
            item.uid = self.allocate_uid();
        } else if self.next_uid <= item.uid {
            self.next_uid = item.uid.saturating_add(1);
        }
        let added_weight = item.weight_kg * item.quantity as f32;
        if self.total_weight_kg() + added_weight > self.max_weight_kg + 1e-4 {
            return Err(JigsawError::Overweight);
        }
        item.x = x;
        item.y = y;
        item.rotated = rotated;
        let (w, h) = item.effective_dims();
        self.check_placement(x, y, w, h, None)?;
        let uid = item.uid;
        self.items.push(item);
        Ok(uid)
    }

    /// Find the first row-major `(x, y, rotated)` slot where `base_w × base_h` fits.
    #[must_use]
    pub fn find_first_fit(
        &self,
        base_w: u8,
        base_h: u8,
        allow_rotate: bool,
        ignore_uid: Option<u64>,
    ) -> Option<(u8, u8, bool)> {
        Self::find_first_fit_in_slice(
            &self.items,
            self.cols,
            self.rows,
            base_w,
            base_h,
            allow_rotate,
            ignore_uid,
        )
    }

    fn find_first_fit_in_slice(
        items: &[JigsawItem],
        cols: u8,
        rows: u8,
        base_w: u8,
        base_h: u8,
        allow_rotate: bool,
        ignore_uid: Option<u64>,
    ) -> Option<(u8, u8, bool)> {
        let bw = base_w.max(1);
        let bh = base_h.max(1);
        for y in 0..rows {
            for x in 0..cols {
                if Self::check_slice(items, cols, rows, x, y, bw, bh, ignore_uid).is_ok() {
                    return Some((x, y, false));
                }
            }
        }
        if allow_rotate && bw != bh {
            for y in 0..rows {
                for x in 0..cols {
                    if Self::check_slice(items, cols, rows, x, y, bh, bw, ignore_uid).is_ok() {
                        return Some((x, y, true));
                    }
                }
            }
        }
        None
    }

    /// Merge into existing compatible stacks first, then auto-place remaining quantity into the grid.
    pub fn add_auto(&mut self, mut item: JigsawItem) -> Result<u64, JigsawError> {
        let added_weight = item.weight_kg * item.quantity as f32;
        if self.total_weight_kg() + added_weight > self.max_weight_kg + 1e-4 {
            return Err(JigsawError::Overweight);
        }

        if item.max_stack > 1 {
            for existing in &mut self.items {
                if existing.row_name == item.row_name
                    && existing.quality == item.quality
                    && existing.quantity < existing.max_stack
                {
                    let room = existing.max_stack - existing.quantity;
                    let take = room.min(item.quantity);
                    existing.quantity += take;
                    item.quantity -= take;
                    if item.quantity == 0 {
                        return Ok(existing.uid);
                    }
                }
            }
        }

        let (x, y, rotated) = self
            .find_first_fit(item.base_w, item.base_h, true, None)
            .ok_or(JigsawError::NoSpace {
                cols: self.cols,
                rows: self.rows,
            })?;
        self.place_item_at(item, x, y, rotated)
    }

    /// Remove an item by UID, returning it if present.
    pub fn remove_item(&mut self, uid: u64) -> Option<JigsawItem> {
        let idx = self.items.iter().position(|i| i.uid == uid)?;
        if self.selected_uid == Some(uid) {
            self.selected_uid = None;
        }
        if self.hover_uid == Some(uid) {
            self.hover_uid = None;
        }
        if self.drag.held_uid == Some(uid) {
            self.drag = JigsawDragState::default();
        }
        Some(self.items.remove(idx))
    }

    /// Immutable reference to an item by UID.
    #[must_use]
    pub fn item(&self, uid: u64) -> Option<&JigsawItem> {
        self.items.iter().find(|i| i.uid == uid)
    }

    /// Mutable reference to an item by UID.
    pub fn item_mut(&mut self, uid: u64) -> Option<&mut JigsawItem> {
        self.items.iter_mut().find(|i| i.uid == uid)
    }

    /// Item currently occupying cell `(cx, cy)`, if any.
    #[must_use]
    pub fn item_at_cell(&self, cx: u8, cy: u8) -> Option<&JigsawItem> {
        self.items.iter().find(|i| i.occupies(cx, cy))
    }

    /// Row-major `cols × rows` occupancy map storing occupying `uid` per cell.
    #[must_use]
    pub fn occupancy_matrix(&self) -> Vec<Option<u64>> {
        let w = usize::from(self.cols);
        let h = usize::from(self.rows);
        let mut matrix = vec![None; w * h];
        for item in &self.items {
            let (iw, ih) = item.effective_dims();
            for dy in 0..ih {
                for dx in 0..iw {
                    let cx = usize::from(item.x + dx);
                    let cy = usize::from(item.y + dy);
                    if cx < w && cy < h {
                        matrix[cy * w + cx] = Some(item.uid);
                    }
                }
            }
        }
        matrix
    }

    /// Move `uid` to `(dst_x, dst_y)` with orientation `rotated`, or swap cleanly when colliding
    /// with exactly one item that fits back into the moved item's origin slot.
    pub fn move_or_swap(
        &mut self,
        uid: u64,
        dst_x: u8,
        dst_y: u8,
        rotated: bool,
    ) -> Result<(), JigsawError> {
        let idx = self
            .items
            .iter()
            .position(|i| i.uid == uid)
            .ok_or(JigsawError::ItemNotFound(uid))?;
        let orig_x = self.items[idx].x;
        let orig_y = self.items[idx].y;
        let orig_rot = self.items[idx].rotated;
        let (bw, bh) = (self.items[idx].base_w, self.items[idx].base_h);
        let (nw, nh) = if rotated { (bh, bw) } else { (bw, bh) };

        match self.check_placement(dst_x, dst_y, nw, nh, Some(uid)) {
            Ok(()) => {
                self.items[idx].x = dst_x;
                self.items[idx].y = dst_y;
                self.items[idx].rotated = rotated;
                Ok(())
            }
            Err(JigsawError::Overlap { blocker_uid, .. }) => {
                // Collect every colliding item under destination footprint; swap only if unique.
                let x1 = u16::from(dst_x) + u16::from(nw);
                let y1 = u16::from(dst_y) + u16::from(nh);
                let mut blockers = Vec::new();
                for other in &self.items {
                    if other.uid == uid {
                        continue;
                    }
                    let (ow, oh) = other.effective_dims();
                    let ox0 = u16::from(other.x);
                    let oy0 = u16::from(other.y);
                    let ox1 = ox0 + u16::from(ow);
                    let oy1 = oy0 + u16::from(oh);
                    if u16::from(dst_x) < ox1 && ox0 < x1 && u16::from(dst_y) < oy1 && oy0 < y1 {
                        blockers.push(other.uid);
                    }
                }
                if blockers.len() != 1 {
                    return Err(JigsawError::Overlap {
                        x: dst_x,
                        y: dst_y,
                        blocker_uid,
                    });
                }
                let other_uid = blockers[0];
                let other_idx = self
                    .items
                    .iter()
                    .position(|i| i.uid == other_uid)
                    .ok_or(JigsawError::ItemNotFound(other_uid))?;
                let other_orig_x = self.items[other_idx].x;
                let other_orig_y = self.items[other_idx].y;
                let other_rot = self.items[other_idx].rotated;
                let (ow, oh) = self.items[other_idx].effective_dims();

                // Temporarily relocate both and validate zero overlaps.
                self.items[idx].x = dst_x;
                self.items[idx].y = dst_y;
                self.items[idx].rotated = rotated;
                self.items[other_idx].x = orig_x;
                self.items[other_idx].y = orig_y;

                let moved_ok = self
                    .check_placement(dst_x, dst_y, nw, nh, Some(uid))
                    .is_ok();
                let other_ok = self
                    .check_placement(orig_x, orig_y, ow, oh, Some(other_uid))
                    .is_ok();
                if moved_ok && other_ok {
                    Ok(())
                } else {
                    self.items[idx].x = orig_x;
                    self.items[idx].y = orig_y;
                    self.items[idx].rotated = orig_rot;
                    self.items[other_idx].x = other_orig_x;
                    self.items[other_idx].y = other_orig_y;
                    self.items[other_idx].rotated = other_rot;
                    Err(JigsawError::Overlap {
                        x: dst_x,
                        y: dst_y,
                        blocker_uid: other_uid,
                    })
                }
            }
            Err(err) => Err(err),
        }
    }

    /// Toggle 90° rotation of item `uid` in place (or preview rotation while held).
    /// Returns the new `rotated` state on success.
    pub fn rotate_item(&mut self, uid: u64) -> Result<bool, JigsawError> {
        if self.drag.held_uid == Some(uid) {
            self.drag.preview_rotated = !self.drag.preview_rotated;
            return Ok(self.drag.preview_rotated);
        }
        let idx = self
            .items
            .iter()
            .position(|i| i.uid == uid)
            .ok_or(JigsawError::ItemNotFound(uid))?;
        let next_rot = !self.items[idx].rotated;
        let (x, y) = (self.items[idx].x, self.items[idx].y);
        let (bw, bh) = (self.items[idx].base_w, self.items[idx].base_h);
        let (nw, nh) = if next_rot { (bh, bw) } else { (bw, bh) };
        self.check_placement(x, y, nw, nh, Some(uid))?;
        self.items[idx].rotated = next_rot;
        Ok(next_rot)
    }

    /// Rotate whichever item is currently dragged, hovered, or selected (called on `R`).
    pub fn rotate_active_or_hovered(&mut self) -> Result<bool, JigsawError> {
        if let Some(uid) = self.drag.held_uid {
            return self.rotate_item(uid);
        }
        if let Some(uid) = self.hover_uid.or(self.selected_uid) {
            return self.rotate_item(uid);
        }
        Err(JigsawError::ItemNotFound(0))
    }

    /// Compact all items deterministically into the top-left cells (largest footprints first).
    /// Atomic: rolls back untouched if any item cannot be re-packed. Returns number of items packed.
    pub fn auto_pack(&mut self) -> usize {
        if self.items.is_empty() {
            return 0;
        }
        let mut sorted = self.items.clone();
        sorted.sort_by(|a, b| {
            let area_a = u16::from(a.base_w) * u16::from(a.base_h);
            let area_b = u16::from(b.base_w) * u16::from(b.base_h);
            let max_a = a.base_w.max(a.base_h);
            let max_b = b.base_w.max(b.base_h);
            area_b
                .cmp(&area_a)
                .then_with(|| max_b.cmp(&max_a))
                .then_with(|| a.uid.cmp(&b.uid))
        });

        let mut packed: Vec<JigsawItem> = Vec::with_capacity(sorted.len());
        for mut item in sorted {
            let Some((x, y, rotated)) = Self::find_first_fit_in_slice(
                &packed,
                self.cols,
                self.rows,
                item.base_w,
                item.base_h,
                true,
                None,
            ) else {
                return 0;
            };
            item.x = x;
            item.y = y;
            item.rotated = rotated;
            packed.push(item);
        }
        let count = packed.len();
        self.items = packed;
        self.drag = JigsawDragState::default();
        count
    }

    /// Synchronize grid contents from an authoritative `oxide_mst::inventory::JigsawContainer`.
    pub fn sync_from_oxide_container(
        &mut self,
        container: &JigsawContainer,
        registry: &MstRegistry,
    ) {
        self.cols = container.width.max(1);
        self.rows = container.height.max(1);
        self.max_weight_kg = container.max_weight;
        self.items.clear();
        for p in &container.placements {
            let def = registry.item(p.instance.item);
            let row_name = def.map_or_else(
                || format!("Item_{}", p.instance.item.0),
                |d| d.row_name.clone(),
            );
            let label = def.map_or_else(|| row_name.clone(), |d| d.display_name.clone());
            let base_w = def.map_or(1, |d| d.grid_w.max(1));
            let base_h = def.map_or(1, |d| d.grid_h.max(1));
            let max_stack = def.map_or(1, |d| if d.stackable { d.max_stack.max(1) } else { 1 });
            let weight_kg = def.map_or(0.5, |d| d.weight.max(0.0));
            let uid = p.instance.uid;
            if self.next_uid <= uid {
                self.next_uid = uid.saturating_add(1);
            }
            self.items.push(JigsawItem {
                uid,
                row_name,
                label,
                base_w,
                base_h,
                x: p.x,
                y: p.y,
                rotated: p.rotated,
                quantity: p.instance.quantity.max(1),
                max_stack,
                weight_kg,
                quality: p.instance.quality,
            });
        }
    }

    /// Summarize item counts by `row_name` for quick recipe / HUD queries.
    #[must_use]
    pub fn to_item_counts(&self) -> HashMap<String, u32> {
        let mut counts = HashMap::new();
        for item in &self.items {
            *counts.entry(item.row_name.clone()).or_insert(0) += item.quantity;
        }
        counts
    }

    /// Render the `6×6` spatial inventory grid with drag-or-click relocation, `[R]` rotation,
    /// and `[Auto-Pack]` controls.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        cell_px: f32,
        registry: &MstRegistry,
    ) -> JigsawUiResponse {
        let mut resp = JigsawUiResponse::default();
        let cell = cell_px.clamp(28.0, 96.0);
        let grid_w = f32::from(self.cols) * cell;
        let grid_h = f32::from(self.rows) * cell;

        oxide_panel_frame().show(ui, |ui| {
            ui.set_width(grid_w.max(240.0));
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Backpack Grid (6×6)")
                        .font(FontId::proportional(15.0))
                        .color(OXIDE_TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Pack").clicked() {
                        if self.auto_pack() > 0 {
                            resp.changed = true;
                            resp.packed = true;
                        }
                    }
                    if ui.small_button("Rotate [R]").clicked()
                        && let Ok(_) = self.rotate_active_or_hovered()
                    {
                        resp.changed = true;
                        resp.rotated_uid =
                            self.drag.held_uid.or(self.hover_uid).or(self.selected_uid);
                    }
                });
            });
            ui.label(
                egui::RichText::new(format!(
                    "Weight: {:.1} / {:.0} kg  •  Drag or Click to Move  •  [R] Rotate",
                    self.total_weight_kg(),
                    self.max_weight_kg
                ))
                .font(FontId::proportional(11.0))
                .color(OXIDE_TEXT_MUTED),
            );
            ui.add_space(6.0);

            let (grid_rect, grid_response) =
                ui.allocate_exact_size(vec2(grid_w, grid_h), Sense::click_and_drag());

            // Update hover cell from pointer position.
            let pointer_pos = grid_response
                .hover_pos()
                .or_else(|| grid_response.interact_pointer_pos());
            let hover_cell = pointer_pos.and_then(|pos| {
                if !grid_rect.contains(pos) {
                    return None;
                }
                let cx = ((pos.x - grid_rect.left()) / cell).floor() as i32;
                let cy = ((pos.y - grid_rect.top()) / cell).floor() as i32;
                if cx >= 0 && cy >= 0 && cx < i32::from(self.cols) && cy < i32::from(self.rows) {
                    Some((cx as u8, cy as u8))
                } else {
                    None
                }
            });
            self.drag.hover_cell = hover_cell;
            self.hover_uid =
                hover_cell.and_then(|(cx, cy)| self.item_at_cell(cx, cy).map(|i| i.uid));

            // Keyboard `R` rotates dragged preview or hovered/selected item in place.
            if ui.input(|i| i.key_pressed(egui::Key::R))
                && let Ok(_) = self.rotate_active_or_hovered()
            {
                resp.changed = true;
                resp.rotated_uid = self.drag.held_uid.or(self.hover_uid).or(self.selected_uid);
            }

            let mut picked_this_frame = false;

            // Start drag or click-pick when no item is currently held.
            if self.drag.held_uid.is_none()
                && (grid_response.drag_started() || grid_response.clicked())
                && let Some((cx, cy)) = hover_cell
                && let Some(item) = self.item_at_cell(cx, cy).cloned()
            {
                self.selected_uid = Some(item.uid);
                resp.selected_uid = Some(item.uid);
                self.drag.held_uid = Some(item.uid);
                self.drag.preview_rotated = item.rotated;
                self.drag.origin_x = item.x;
                self.drag.origin_y = item.y;
                self.drag.origin_rotated = item.rotated;
                picked_this_frame = true;
            }

            // Drop on drag stop or second click.
            if let Some(held_uid) = self.drag.held_uid
                && !picked_this_frame
                && (grid_response.drag_stopped() || grid_response.clicked())
            {
                let preview_rot = self.drag.preview_rotated;
                if let Some((dst_x, dst_y)) = hover_cell {
                    if self
                        .move_or_swap(held_uid, dst_x, dst_y, preview_rot)
                        .is_ok()
                    {
                        resp.changed = true;
                        resp.moved_uid = Some(held_uid);
                    } else if preview_rot != self.drag.origin_rotated {
                        // Restore origin orientation cleanly if destination was blocked.
                        let (ox, oy, orot) = (
                            self.drag.origin_x,
                            self.drag.origin_y,
                            self.drag.origin_rotated,
                        );
                        if let Some(it) = self.item_mut(held_uid) {
                            it.x = ox;
                            it.y = oy;
                            it.rotated = orot;
                        }
                    }
                }
                self.drag.held_uid = None;
            }

            // Draw cells and items.
            let painter = ui.painter();
            for cy in 0..self.rows {
                for cx in 0..self.cols {
                    let cell_rect = Rect::from_min_size(
                        pos2(
                            grid_rect.left() + f32::from(cx) * cell + 1.0,
                            grid_rect.top() + f32::from(cy) * cell + 1.0,
                        ),
                        vec2(cell - 2.0, cell - 2.0),
                    );
                    let is_hovered = hover_cell == Some((cx, cy));
                    painter.rect_filled(
                        cell_rect,
                        4.0,
                        if is_hovered {
                            OXIDE_BG_CELL_HOVER
                        } else {
                            OXIDE_BG_CELL
                        },
                    );
                    painter.rect_stroke(
                        cell_rect,
                        4.0,
                        Stroke::new(1.0, OXIDE_BORDER_MUTED),
                        StrokeKind::Inside,
                    );
                }
            }

            for item in &self.items {
                let is_held = self.drag.held_uid == Some(item.uid);
                let (iw, ih) = item.effective_dims();
                let tile_rect = Rect::from_min_size(
                    pos2(
                        grid_rect.left() + f32::from(item.x) * cell + 2.5,
                        grid_rect.top() + f32::from(item.y) * cell + 2.5,
                    ),
                    vec2(f32::from(iw) * cell - 5.0, f32::from(ih) * cell - 5.0),
                );
                let selected = self.selected_uid == Some(item.uid);
                let border_col = if selected {
                    OXIDE_ACCENT_BRIGHT
                } else {
                    quality_accent(item.quality)
                };
                let fill = if is_held {
                    Color32::from_rgba_premultiplied(30, 44, 52, 130)
                } else {
                    Color32::from_rgba_premultiplied(28, 38, 46, 236)
                };
                painter.rect_filled(tile_rect, 5.0, fill);
                painter.rect_stroke(
                    tile_rect,
                    5.0,
                    Stroke::new(if selected { 2.0 } else { 1.3 }, border_col),
                    StrokeKind::Inside,
                );
                let definition = registry
                    .item_by_row
                    .get(&item.row_name)
                    .and_then(|&id| registry.item(id));
                let icon = super::item_icons::for_item(definition, &item.row_name);
                let size = (tile_rect.height() * 0.66).min(cell * 0.70);
                let wide = iw > 1;
                let icon_x = if wide {
                    tile_rect.left() + cell * 0.44
                } else {
                    tile_rect.center().x
                };
                icon.paint(
                    painter,
                    pos2(icon_x, tile_rect.center().y),
                    size,
                    OXIDE_TEXT_PRIMARY,
                );
                if wide {
                    painter.with_clip_rect(tile_rect.shrink(3.0)).text(
                        pos2(tile_rect.left() + cell * 0.84, tile_rect.top() + 5.0),
                        Align2::LEFT_TOP,
                        &item.label,
                        FontId::proportional(10.5),
                        OXIDE_TEXT_PRIMARY,
                    );
                }
                if item.quantity > 1 {
                    painter.text(
                        tile_rect.right_bottom() - vec2(3.0, 2.0),
                        Align2::RIGHT_BOTTOM,
                        item.quantity.to_string(),
                        FontId::proportional(9.5),
                        OXIDE_TEXT_MUTED,
                    );
                }
                ui.interact(
                    tile_rect,
                    ui.id().with(("inventory-item", item.uid)),
                    egui::Sense::hover(),
                )
                .on_hover_text(format!("{} · {}×{} cells", item.label, iw, ih));
            }

            // Draw drag ghost footprint over hover cell.
            if let Some(held_uid) = self.drag.held_uid
                && let Some((hx, hy)) = hover_cell
                && let Some(held) = self.item(held_uid)
            {
                let (pw, ph) = if self.drag.preview_rotated {
                    (held.base_h, held.base_w)
                } else {
                    (held.base_w, held.base_h)
                };
                let valid = self.fits_at(hx, hy, pw, ph, Some(held_uid));
                let ghost_rect = Rect::from_min_size(
                    pos2(
                        grid_rect.left() + f32::from(hx) * cell + 2.0,
                        grid_rect.top() + f32::from(hy) * cell + 2.0,
                    ),
                    vec2(f32::from(pw) * cell - 4.0, f32::from(ph) * cell - 4.0),
                );
                let (fill, stroke) = if valid {
                    (
                        Color32::from_rgba_premultiplied(72, 192, 148, 76),
                        OXIDE_ACCENT_BRIGHT,
                    )
                } else {
                    (
                        Color32::from_rgba_premultiplied(220, 74, 68, 86),
                        OXIDE_ACCENT_CRIMSON,
                    )
                };
                painter.rect_filled(ghost_rect, 5.0, fill);
                painter.rect_stroke(
                    ghost_rect,
                    5.0,
                    Stroke::new(2.0, stroke),
                    StrokeKind::Inside,
                );
            }
        });

        resp
    }
}

// ============================================================================
// 2. 8-Sector Radial Building Wheel
// ============================================================================

/// The 8 modular building categories on [`RadialBuildWheel`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuildCategory {
    #[default]
    Foundation,
    Wall,
    Doorway,
    FloorCeiling,
    Stairs,
    Roof,
    Workbench,
    Campfire,
}

impl BuildCategory {
    /// Canonical clockwise sector ordering starting from 12 o'clock (`Foundation`).
    pub const ALL: [Self; 8] = [
        Self::Foundation,
        Self::Wall,
        Self::Doorway,
        Self::FloorCeiling,
        Self::Stairs,
        Self::Roof,
        Self::Workbench,
        Self::Campfire,
    ];

    /// Sector index in `0..8`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Foundation => 0,
            Self::Wall => 1,
            Self::Doorway => 2,
            Self::FloorCeiling => 3,
            Self::Stairs => 4,
            Self::Roof => 5,
            Self::Workbench => 6,
            Self::Campfire => 7,
        }
    }

    /// Resolve a sector index `0..8` into [`BuildCategory`].
    #[inline]
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Foundation),
            1 => Some(Self::Wall),
            2 => Some(Self::Doorway),
            3 => Some(Self::FloorCeiling),
            4 => Some(Self::Stairs),
            5 => Some(Self::Roof),
            6 => Some(Self::Workbench),
            7 => Some(Self::Campfire),
            _ => None,
        }
    }

    /// Player-visible display label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Foundation => "Foundation",
            Self::Wall => "Wall",
            Self::Doorway => "Doorway",
            Self::FloorCeiling => "Floor/Ceiling",
            Self::Stairs => "Stairs",
            Self::Roof => "Roof",
            Self::Workbench => "Workbench",
            Self::Campfire => "Campfire",
        }
    }

    /// Compact sector tag code drawn inside each radial slice.
    #[must_use]
    pub const fn short_code(self) -> &'static str {
        match self {
            Self::Foundation => "FND",
            Self::Wall => "WAL",
            Self::Doorway => "DOR",
            Self::FloorCeiling => "FLR",
            Self::Stairs => "STR",
            Self::Roof => "ROF",
            Self::Workbench => "WRK",
            Self::Campfire => "CMP",
        }
    }

    /// Canonical `oxide_mst` buildable row identifier for placement queries.
    #[must_use]
    pub const fn buildable_row(self) -> &'static str {
        match self {
            Self::Foundation => "Wooden_Foundation",
            Self::Wall => "Wooden_Wall",
            Self::Doorway => "Wooden_Wall_Doorframe",
            Self::FloorCeiling => "Wooden_Ceiling",
            Self::Stairs => "Wooden_Stairs_Ramp",
            Self::Roof => "Wooden_Roof_Sloped",
            Self::Workbench => "Workbench",
            Self::Campfire => "Campfire",
        }
    }

    /// Concise material cost readout displayed inside the wheel hub.
    #[must_use]
    pub const fn cost_summary(self) -> &'static str {
        match self {
            Self::Foundation => "5 Planks",
            Self::Wall => "3 Planks",
            Self::Doorway => "3 Planks",
            Self::FloorCeiling => "3 Planks",
            Self::Stairs => "4 Planks",
            Self::Roof => "3 Planks",
            Self::Workbench => "8 Logs, 2 Stone, 1 Fiber",
            Self::Campfire => "2 Sticks, 3 Stone, 2 Fiber",
        }
    }

    /// Clockwise center angle in radians from 12 o'clock (`0.0` .. `7 * PI / 4`).
    #[inline]
    #[must_use]
    pub const fn center_angle_rad(self) -> f32 {
        (self.index() as f32) * (TAU / 8.0)
    }
}

/// 8-sector radial building selector wheel with hover angle math and `egui` painter UI.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RadialBuildWheel {
    pub open: bool,
    pub selected: BuildCategory,
    pub hovered: Option<BuildCategory>,
    pub inner_radius_px: f32,
    pub outer_radius_px: f32,
    pub rotation_quarter_turns: u8,
}

impl Default for RadialBuildWheel {
    fn default() -> Self {
        Self::new()
    }
}

impl RadialBuildWheel {
    /// Construct a closed radial wheel with Oxide's standard `46 px .. 154 px` ring radii.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            open: false,
            selected: BuildCategory::Foundation,
            hovered: None,
            inner_radius_px: 46.0,
            outer_radius_px: 154.0,
            rotation_quarter_turns: 0,
        }
    }

    /// Open the radial wheel and reset transient hover state.
    pub fn open_wheel(&mut self) {
        self.open = true;
        self.hovered = None;
    }

    /// Close the radial wheel without changing [`Self::selected`].
    pub fn close_wheel(&mut self) {
        self.open = false;
        self.hovered = None;
    }

    /// Toggle open/closed state.
    pub fn toggle(&mut self) {
        if self.open {
            self.close_wheel();
        } else {
            self.open_wheel();
        }
    }

    /// Advance 90° snap orientation for the active building piece.
    pub fn rotate_cw(&mut self) {
        self.rotation_quarter_turns = (self.rotation_quarter_turns + 1) % 4;
    }

    /// Compute which of the 8 sectors corresponds to screen-space offset `(dx, dy)`
    /// relative to the wheel center (`+x` right, `+y` down), returning `None` inside
    /// `inner_deadzone`.
    #[must_use]
    pub fn sector_for_offset(dx: f32, dy: f32, inner_deadzone: f32) -> Option<BuildCategory> {
        let dist = dx.hypot(dy);
        if !dist.is_finite() || dist < inner_deadzone.max(0.0) {
            return None;
        }
        // `dx.atan2(-dy)` yields 0 at 12 o'clock (-Y), increasing clockwise.
        let clockwise_rad = dx.atan2(-dy).rem_euclid(TAU);
        let sector_arc = TAU / 8.0;
        let shifted = (clockwise_rad + sector_arc * 0.5).rem_euclid(TAU);
        let idx = (shifted / sector_arc).floor() as usize % 8;
        BuildCategory::from_index(idx)
    }

    /// Update [`Self::hovered`] given wheel `center` and pointer position in screen coordinates.
    pub fn update_hover(&mut self, center: Pos2, pointer: Pos2) -> Option<BuildCategory> {
        self.hovered = Self::sector_for_offset(
            pointer.x - center.x,
            pointer.y - center.y,
            self.inner_radius_px * 0.85,
        );
        self.hovered
    }

    /// Confirm hovered sector (or retain [`Self::selected`] if inside deadzone) and close wheel.
    pub fn confirm_selection(&mut self) -> BuildCategory {
        if let Some(cat) = self.hovered {
            self.selected = cat;
        }
        self.open = false;
        self.hovered = None;
        self.selected
    }

    /// Render the 8-sector radial building wheel centered at `center`.
    /// Returns `Some(BuildCategory)` when a slice is clicked to confirm placement.
    pub fn ui(&mut self, ui: &mut egui::Ui, center: Pos2) -> Option<BuildCategory> {
        if !self.open {
            return None;
        }
        let diameter = self.outer_radius_px * 2.15;
        let hit_rect = Rect::from_center_size(center, vec2(diameter, diameter));
        let response = ui.interact(
            hit_rect,
            ui.id().with("oxide_radial_build_wheel"),
            Sense::click(),
        );

        if let Some(pointer) = response
            .hover_pos()
            .or_else(|| response.interact_pointer_pos())
        {
            self.update_hover(center, pointer);
        }
        if ui.input(|i| i.key_pressed(egui::Key::R)) {
            self.rotate_cw();
        }

        let painter = ui.painter();
        painter.circle_filled(
            center,
            self.outer_radius_px + 8.0,
            Color32::from_rgba_premultiplied(10, 14, 18, 190),
        );

        let sector_arc = TAU / 8.0;
        let arc_steps = 8usize;
        let r_in = self.inner_radius_px + 3.0;
        let r_out = self.outer_radius_px;

        for cat in BuildCategory::ALL {
            let center_cw = cat.center_angle_rad();
            let start_cw = center_cw - sector_arc * 0.48;
            let end_cw = center_cw + sector_arc * 0.48;
            let is_hovered = self.hovered == Some(cat);
            let is_selected = self.selected == cat;

            let fill = if is_hovered {
                Color32::from_rgba_premultiplied(72, 192, 148, 175)
            } else if is_selected {
                Color32::from_rgba_premultiplied(44, 102, 86, 175)
            } else {
                Color32::from_rgba_premultiplied(24, 31, 39, 220)
            };

            for step in 0..arc_steps {
                let t0 = step as f32 / arc_steps as f32;
                let t1 = (step + 1) as f32 / arc_steps as f32;
                let a0 = start_cw + (end_cw - start_cw) * t0 - FRAC_PI_2;
                let a1 = start_cw + (end_cw - start_cw) * t1 - FRAC_PI_2;
                let p_in0 = pos2(center.x + r_in * a0.cos(), center.y + r_in * a0.sin());
                let p_out0 = pos2(center.x + r_out * a0.cos(), center.y + r_out * a0.sin());
                let p_out1 = pos2(center.x + r_out * a1.cos(), center.y + r_out * a1.sin());
                let p_in1 = pos2(center.x + r_in * a1.cos(), center.y + r_in * a1.sin());
                painter.add(Shape::convex_polygon(
                    vec![p_in0, p_out0, p_out1, p_in1],
                    fill,
                    Stroke::NONE,
                ));
            }

            // Sector divider & outer highlight arc
            let div_a = (center_cw - sector_arc * 0.5) - FRAC_PI_2;
            painter.line_segment(
                [
                    pos2(center.x + r_in * div_a.cos(), center.y + r_in * div_a.sin()),
                    pos2(
                        center.x + r_out * div_a.cos(),
                        center.y + r_out * div_a.sin(),
                    ),
                ],
                Stroke::new(1.2, OXIDE_BORDER_MUTED),
            );

            // Label at mid-radius
            let mid_a = center_cw - FRAC_PI_2;
            let mid_r = (r_in + r_out) * 0.52;
            let label_pos = pos2(
                center.x + mid_r * mid_a.cos(),
                center.y + mid_r * mid_a.sin(),
            );
            painter.text(
                label_pos + vec2(0.0, -7.0),
                Align2::CENTER_CENTER,
                cat.short_code(),
                FontId::proportional(11.0),
                if is_hovered {
                    Color32::from_rgb(12, 16, 18)
                } else {
                    OXIDE_ACCENT_BRIGHT
                },
            );
            painter.text(
                label_pos + vec2(0.0, 8.0),
                Align2::CENTER_CENTER,
                cat.label(),
                FontId::proportional(10.5),
                if is_hovered {
                    Color32::from_rgb(12, 16, 18)
                } else {
                    OXIDE_TEXT_PRIMARY
                },
            );
        }

        painter.circle_stroke(center, r_out, Stroke::new(1.8, OXIDE_ACCENT_EMERALD));
        painter.circle_filled(center, self.inner_radius_px, OXIDE_BG_PANEL);
        painter.circle_stroke(
            center,
            self.inner_radius_px,
            Stroke::new(1.6, OXIDE_ACCENT_EMERALD),
        );

        let active = self.hovered.unwrap_or(self.selected);
        painter.text(
            center + vec2(0.0, -13.0),
            Align2::CENTER_CENTER,
            active.label(),
            FontId::proportional(12.5),
            OXIDE_TEXT_PRIMARY,
        );
        painter.text(
            center + vec2(0.0, 2.0),
            Align2::CENTER_CENTER,
            active.cost_summary(),
            FontId::proportional(10.5),
            OXIDE_ACCENT_AMBER,
        );
        painter.text(
            center + vec2(0.0, 17.0),
            Align2::CENTER_CENTER,
            format!("{}° [R]", u16::from(self.rotation_quarter_turns) * 90),
            FontId::proportional(9.5),
            OXIDE_TEXT_MUTED,
        );

        if response.clicked() && self.hovered.is_some() {
            Some(self.confirm_selection())
        } else {
            None
        }
    }
}

// ============================================================================
// 3A. Fishing Tension-Bar Minigame
// ============================================================================

/// High-level phase of the Oxide fishing minigame widget.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FishingPhase {
    #[default]
    Idle,
    Charging,
    WaitingBite,
    Reeling,
    Caught,
    Escaped,
}

/// Event emitted when fishing state transitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FishingAction {
    CastStarted,
    CastReleased,
    CaughtFish {
        fish_name: String,
        quality: QualityTier,
    },
    LineSnappedOrEscaped {
        fish_name: String,
    },
    Cancelled,
    Reeling(bool),
}

/// Interactive fishing tension-bar minigame (`300 px` track / `100 px` zone / `50 px` fish).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishingMinigame {
    pub open: bool,
    pub phase: FishingPhase,
    pub fish_name: String,
    pub water_name: String,
    pub difficulty: u32,
    pub behavior: FishBehavior,
    pub charge: f32,
    pub charge_rising: bool,
    pub bite_timer_s: f32,
    pub fish_pos: f32,
    pub fish_vel: f32,
    pub fish_target: f32,
    pub behavior_timer_s: f32,
    pub catch_bar_pos: f32,
    pub catch_progress: f32,
    pub tension: f32,
    pub reeling: bool,
    pub last_catch: Option<(String, QualityTier)>,
    pub rng: DeterministicRng,
}

impl Default for FishingMinigame {
    fn default() -> Self {
        Self::new()
    }
}

impl FishingMinigame {
    /// Construct a new idle fishing minigame with deterministic PRNG.
    #[must_use]
    pub fn new() -> Self {
        Self {
            open: false,
            phase: FishingPhase::Idle,
            fish_name: "Silver Salmon".to_string(),
            water_name: "Tidewater Pier".to_string(),
            difficulty: 35,
            behavior: FishBehavior::Mixed,
            charge: 0.0,
            charge_rising: true,
            bite_timer_s: 0.0,
            fish_pos: 0.55,
            fish_vel: 0.0,
            fish_target: 0.55,
            behavior_timer_s: 0.9,
            catch_bar_pos: 0.0,
            catch_progress: START_PROGRESS,
            tension: 0.0,
            reeling: false,
            last_catch: None,
            rng: DeterministicRng::new(0x4F58_4944_4649_5348),
        }
    }

    /// Populate UI minigame state directly from an active `oxide_mst::fishing::HookedMinigameState`.
    #[must_use]
    pub fn from_oxide_hooked(
        hooked: &HookedMinigameState,
        fish_name: impl Into<String>,
        water_name: impl Into<String>,
    ) -> Self {
        let mut out = Self::new();
        out.open = true;
        out.phase = FishingPhase::Reeling;
        out.fish_name = fish_name.into();
        out.water_name = water_name.into();
        out.difficulty = hooked.difficulty;
        out.behavior = hooked.behavior;
        out.fish_pos = hooked.fish_pos;
        out.fish_vel = hooked.fish_vel;
        out.fish_target = hooked.fish_target;
        out.behavior_timer_s = hooked.behavior_timer_s;
        out.catch_bar_pos = hooked.catch_area_pos;
        out.catch_progress = hooked.catch_progress;
        out.reeling = hooked.reeling;
        out.tension = if hooked.is_overlapping() { 0.25 } else { 0.55 };
        out
    }

    /// Begin charging a cast.
    pub fn start_cast(&mut self) {
        self.open = true;
        self.phase = FishingPhase::Charging;
        self.charge = 0.0;
        self.charge_rising = true;
        self.tension = 0.0;
    }

    /// Release charged cast and await a bite.
    pub fn release_cast(&mut self) {
        if self.phase == FishingPhase::Charging {
            self.phase = FishingPhase::WaitingBite;
            self.bite_timer_s = 2.5 + (1.0 - self.charge.clamp(0.0, 1.0)) * 1.5;
        }
    }

    /// Enter active reel-in minigame immediately with a hooked species.
    pub fn hook_fish(
        &mut self,
        fish_name: impl Into<String>,
        water_name: impl Into<String>,
        difficulty: u32,
        behavior: FishBehavior,
    ) {
        self.open = true;
        self.phase = FishingPhase::Reeling;
        self.fish_name = fish_name.into();
        self.water_name = water_name.into();
        self.difficulty = difficulty.clamp(1, 100);
        self.behavior = behavior;
        self.fish_pos = 0.55;
        self.fish_vel = 0.0;
        self.fish_target = 0.65;
        self.behavior_timer_s = 0.9;
        self.catch_bar_pos = 0.25;
        self.catch_progress = START_PROGRESS;
        self.tension = 0.15;
        self.reeling = false;
    }

    /// Set whether the angler is currently holding the reel input.
    pub fn set_reeling(&mut self, reeling: bool) {
        self.reeling = reeling;
    }

    /// True if the `50 px` fish box currently overlaps the `100 px` catch area on the `300 px` track.
    #[inline]
    #[must_use]
    pub fn is_overlapping(&self) -> bool {
        let c_min = self.catch_bar_pos * (WIDGET_SIZE - CATCH_AREA_SIZE);
        let c_max = c_min + CATCH_AREA_SIZE;
        let f_min = self.fish_pos * (WIDGET_SIZE - FISH_SIZE);
        let f_max = f_min + FISH_SIZE;
        f_max >= c_min && f_min <= c_max
    }

    /// Advance minigame physics by `dt` seconds.
    pub fn step(&mut self, dt: f32) -> Option<FishingAction> {
        let dt = dt.max(0.0);
        if dt <= 0.0 {
            return None;
        }
        match self.phase {
            FishingPhase::Idle | FishingPhase::Caught | FishingPhase::Escaped => None,
            FishingPhase::Charging => {
                let delta = 2.0 * dt;
                if self.charge_rising {
                    self.charge += delta;
                    if self.charge >= 1.0 {
                        self.charge = 1.0;
                        self.charge_rising = false;
                    }
                } else {
                    self.charge -= delta;
                    if self.charge <= 0.0 {
                        self.charge = 0.0;
                        self.charge_rising = true;
                    }
                }
                None
            }
            FishingPhase::WaitingBite => {
                self.bite_timer_s = (self.bite_timer_s - dt).max(0.0);
                if self.bite_timer_s <= 0.0 {
                    let name = self.fish_name.clone();
                    let water = self.water_name.clone();
                    self.hook_fish(name, water, self.difficulty, self.behavior);
                }
                None
            }
            FishingPhase::Reeling => {
                let mut remaining = dt;
                while remaining > 0.0 {
                    let slice = remaining.min(1.0 / 60.0);
                    remaining -= slice;

                    let bar_delta = if self.reeling {
                        REEL_IN_SPEED * slice
                    } else {
                        -REEL_IN_SPEED * slice
                    };
                    self.catch_bar_pos = (self.catch_bar_pos + bar_delta).clamp(0.0, 1.0);

                    self.behavior_timer_s -= slice;
                    if self.behavior_timer_s <= 0.0 {
                        self.fish_target = match self.behavior {
                            FishBehavior::Smooth => self.rng.range_f32(0.15, 0.85),
                            FishBehavior::Sinker => self.rng.range_f32(0.05, 0.45),
                            FishBehavior::Floater => self.rng.range_f32(0.55, 0.95),
                            FishBehavior::Dart => self.rng.range_f32(0.05, 0.95),
                            FishBehavior::Mixed => self.rng.range_f32(0.10, 0.90),
                        };
                        self.behavior_timer_s = match self.behavior {
                            FishBehavior::Dart => self.rng.range_f32(0.35, 0.85),
                            FishBehavior::Smooth => self.rng.range_f32(1.2, 2.2),
                            _ => self.rng.range_f32(0.65, 1.6),
                        };
                    }

                    let base_accel = calculate_fish_acceleration(self.difficulty);
                    let (accel_scale, max_speed, damping) = match self.behavior {
                        FishBehavior::Smooth => (0.65, 0.45 * base_accel, 2.5),
                        FishBehavior::Dart => (1.55, 0.72 * base_accel.max(0.6), 1.2),
                        _ => (1.0, 0.58 * base_accel, 1.6),
                    };
                    let diff = self.fish_target - self.fish_pos;
                    let dir = if diff.abs() < 0.015 {
                        0.0
                    } else {
                        diff.signum()
                    };
                    self.fish_vel += dir * base_accel * accel_scale * slice;
                    self.fish_vel *= (1.0 - damping * slice).max(0.0);
                    self.fish_vel = self.fish_vel.clamp(-max_speed, max_speed);
                    self.fish_pos = (self.fish_pos + self.fish_vel * slice).clamp(0.0, 1.0);

                    if self.is_overlapping() {
                        self.catch_progress = (self.catch_progress + CATCH_SPEED * slice).min(1.0);
                        let tension_delta = if self.reeling { 0.12 } else { -0.38 };
                        self.tension = (self.tension + tension_delta * slice).clamp(0.0, 1.0);
                    } else {
                        self.catch_progress = (self.catch_progress - CATCH_SPEED * slice).max(0.0);
                        let tension_delta = if self.reeling { 0.44 } else { -0.45 };
                        self.tension = (self.tension + tension_delta * slice).clamp(0.0, 1.0);
                    }

                    if self.catch_progress >= 1.0 {
                        self.phase = FishingPhase::Caught;
                        let quality = roll_fish_quality(&mut self.rng);
                        self.last_catch = Some((self.fish_name.clone(), quality));
                        return Some(FishingAction::CaughtFish {
                            fish_name: self.fish_name.clone(),
                            quality,
                        });
                    }
                    if self.catch_progress <= 0.0 || self.tension >= 1.0 {
                        self.phase = FishingPhase::Escaped;
                        return Some(FishingAction::LineSnappedOrEscaped {
                            fish_name: self.fish_name.clone(),
                        });
                    }
                }
                None
            }
        }
    }

    /// Render the fishing tension bar minigame panel in `egui`.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Option<FishingAction> {
        let was_reeling = self.reeling;
        let mut out = None;
        oxide_panel_frame().show(ui, |ui| {
            ui.set_width(340.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("Fishing — {}", self.water_name))
                        .font(FontId::proportional(14.5))
                        .color(OXIDE_TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Close").clicked() {
                        self.open = false;
                        out = Some(FishingAction::Cancelled);
                    }
                });
            });

            let phase_txt = match self.phase {
                FishingPhase::Idle => "Ready to cast line",
                FishingPhase::Charging => "Charging cast distance...",
                FishingPhase::WaitingBite => "Waiting for a bite...",
                FishingPhase::Reeling => "Hooked! Keep fish inside emerald zone",
                FishingPhase::Caught => "Fish landed!",
                FishingPhase::Escaped => "Line snapped / Fish escaped",
            };
            ui.label(
                egui::RichText::new(format!("{}  •  {}", self.fish_name, phase_txt))
                    .font(FontId::proportional(11.5))
                    .color(OXIDE_ACCENT_AMBER),
            );
            ui.add_space(6.0);
            if self.phase == FishingPhase::Charging {
                draw_progress_meter(ui, "Cast distance", self.charge, OXIDE_ACCENT_AMBER);
            }

            // Track rendering (scaled horizontally to fit 300px clean bar).
            let track_w = WIDGET_SIZE;
            let track_h = 26.0;
            let (track_rect, track_resp) =
                ui.allocate_exact_size(vec2(track_w, track_h), Sense::click_and_drag());
            let painter = ui.painter();
            painter.rect_filled(track_rect, 6.0, OXIDE_BG_CELL);
            painter.rect_stroke(
                track_rect,
                6.0,
                Stroke::new(1.0, OXIDE_BORDER_MUTED),
                StrokeKind::Inside,
            );

            // 100 px catch zone
            let zone_x = track_rect.left() + self.catch_bar_pos * (track_w - CATCH_AREA_SIZE);
            let zone_rect = Rect::from_min_size(
                pos2(zone_x, track_rect.top() + 2.0),
                vec2(CATCH_AREA_SIZE, track_h - 4.0),
            );
            painter.rect_filled(
                zone_rect,
                4.0,
                Color32::from_rgba_premultiplied(72, 192, 148, 130),
            );
            painter.rect_stroke(
                zone_rect,
                4.0,
                Stroke::new(1.4, OXIDE_ACCENT_BRIGHT),
                StrokeKind::Inside,
            );

            // 50 px fish marker
            let fish_x = track_rect.left() + self.fish_pos * (track_w - FISH_SIZE);
            let fish_rect = Rect::from_min_size(
                pos2(fish_x, track_rect.top() + 5.0),
                vec2(FISH_SIZE, track_h - 10.0),
            );
            painter.rect_filled(
                fish_rect,
                4.0,
                if self.is_overlapping() {
                    OXIDE_ACCENT_AMBER
                } else {
                    OXIDE_ACCENT_CRIMSON
                },
            );

            ui.add_space(6.0);
            draw_progress_meter(ui, "Progress", self.catch_progress, OXIDE_ACCENT_EMERALD);
            let tension_col = if self.tension > 0.78 {
                OXIDE_ACCENT_CRIMSON
            } else if self.tension > 0.48 {
                OXIDE_ACCENT_AMBER
            } else {
                OXIDE_ACCENT_SKY
            };
            draw_progress_meter(ui, "Line Tension", self.tension, tension_col);
            ui.add_space(6.0);

            if self.phase == FishingPhase::Reeling {
                let held = track_resp.is_pointer_button_down_on()
                    || ui.input(|i| i.key_down(egui::Key::Space));
                self.reeling = held;
            }

            ui.horizontal(|ui| match self.phase {
                FishingPhase::Idle | FishingPhase::Caught | FishingPhase::Escaped => {
                    if ui.button("Cast Line").clicked() {
                        self.start_cast();
                        out = Some(FishingAction::CastStarted);
                    }
                }
                FishingPhase::Charging => {
                    if ui.button("Release Cast").clicked() {
                        self.release_cast();
                        out = Some(FishingAction::CastReleased);
                    }
                }
                FishingPhase::WaitingBite => {
                    ui.label(
                        egui::RichText::new(format!("Bite in {:.1} s", self.bite_timer_s))
                            .font(FontId::proportional(11.5))
                            .color(OXIDE_TEXT_MUTED),
                    );
                }
                FishingPhase::Reeling => {
                    let reel_btn = ui.add(egui::Button::new("Hold [Space / LMB] Reel"));
                    if reel_btn.is_pointer_button_down_on() {
                        self.reeling = true;
                    }
                }
            });
        });
        out.or_else(|| {
            (self.reeling != was_reeling).then_some(FishingAction::Reeling(self.reeling))
        })
    }
}

// ============================================================================
// 3B. Farming Plot Growth & Watering UI
// ============================================================================

/// Discrete lifecycle stage of a planted crop socket.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CropStage {
    #[default]
    Empty,
    Seedling,
    Sprout,
    Flowering,
    Mature,
    Decayed,
}

impl CropStage {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Empty => "Empty",
            Self::Seedling => "Seedling",
            Self::Sprout => "Sprout",
            Self::Flowering => "Flowering",
            Self::Mature => "Mature",
            Self::Decayed => "Decayed",
        }
    }
}

/// User action emitted by [`FarmPlotState::ui`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FarmUiAction {
    Plant { plot_id: u32, slot_idx: usize },
    Water { plot_id: u32, slot_idx: usize },
    Fertilize { plot_id: u32, slot_idx: usize },
    Cure { plot_id: u32, slot_idx: usize },
    Harvest { plot_id: u32, slot_idx: usize },
}

/// Per-socket crop hydration, fertilizer, and growth state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CropSlotState {
    pub crop_name: Option<String>,
    pub stage: CropStage,
    pub growth_progress_s: f32,
    pub growth_duration_s: f32,
    pub water: f32,
    pub fertilizer: f32,
    pub has_uv: bool,
    pub is_watered_via_sprinkler: bool,
    pub is_sick: bool,
    pub is_decayed: bool,
    pub is_mature: bool,
    pub quality: QualityTier,
}

impl Default for CropSlotState {
    fn default() -> Self {
        Self {
            crop_name: None,
            stage: CropStage::Empty,
            growth_progress_s: 0.0,
            growth_duration_s: 60.0,
            water: 0.0,
            fertilizer: 0.0,
            has_uv: true,
            is_watered_via_sprinkler: false,
            is_sick: false,
            is_decayed: false,
            is_mature: false,
            quality: QualityTier::Bronze,
        }
    }
}

impl CropSlotState {
    /// Normalized growth progress in `[0.0, 1.0]`.
    #[inline]
    #[must_use]
    pub fn growth_fraction(&self) -> f32 {
        if self.crop_name.is_none() {
            return 0.0;
        }
        if self.is_mature {
            return 1.0;
        }
        if self.growth_duration_s <= 0.0 {
            1.0
        } else {
            (self.growth_progress_s / self.growth_duration_s).clamp(0.0, 1.0)
        }
    }
}

/// Farm plot survival UI state tracking `1`, `2`, or `4` crop sockets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FarmPlotState {
    pub plot_id: u32,
    pub size: PlotSize,
    pub sky_exposed: bool,
    pub sprinkler_active: bool,
    pub uv_lamp_active: bool,
    pub slots: Vec<CropSlotState>,
}

impl FarmPlotState {
    /// Create a farm plot state matching `PlotSize` socket count (`1`, `2`, or `4`).
    #[must_use]
    pub fn new(plot_id: u32, size: PlotSize, sky_exposed: bool) -> Self {
        Self {
            plot_id,
            size,
            sky_exposed,
            sprinkler_active: false,
            uv_lamp_active: false,
            slots: vec![CropSlotState::default(); size.socket_count()],
        }
    }

    /// Plant a seed into `slot_idx`.
    pub fn plant(
        &mut self,
        slot_idx: usize,
        crop_name: impl Into<String>,
        growth_duration_s: f32,
    ) -> Result<(), &'static str> {
        let slot = self.slots.get_mut(slot_idx).ok_or("Invalid farm slot")?;
        if slot.crop_name.is_some() && !slot.is_decayed {
            return Err("Farm slot already occupied");
        }
        *slot = CropSlotState {
            crop_name: Some(crop_name.into()),
            stage: CropStage::Seedling,
            growth_progress_s: 0.0,
            growth_duration_s: growth_duration_s.max(1.0),
            water: 30.0,
            fertilizer: 0.0,
            has_uv: self.sky_exposed || self.uv_lamp_active,
            is_watered_via_sprinkler: self.sprinkler_active,
            is_sick: false,
            is_decayed: false,
            is_mature: false,
            quality: QualityTier::Bronze,
        };
        Ok(())
    }

    /// Manually irrigate one slot (`+WATER_ADD` capped to `MAX_STORAGE`).
    pub fn water_slot(&mut self, slot_idx: usize, amount: f32) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            slot.water = (slot.water + amount.max(0.0)).clamp(0.0, MAX_STORAGE);
        }
    }

    /// Manually irrigate every occupied slot in the plot.
    pub fn water_all(&mut self, amount: f32) {
        for slot in &mut self.slots {
            if slot.crop_name.is_some() {
                slot.water = (slot.water + amount.max(0.0)).clamp(0.0, MAX_STORAGE);
            }
        }
    }

    /// Apply fertilizer (`+FERTILIZER_ADD` capped to `MAX_STORAGE`).
    pub fn fertilize_slot(&mut self, slot_idx: usize, amount: f32) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            slot.fertilizer = (slot.fertilizer + amount.max(0.0)).clamp(0.0, MAX_STORAGE);
        }
    }

    /// Cure sickness on `slot_idx`.
    pub fn cure_slot(&mut self, slot_idx: usize) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            slot.is_sick = false;
        }
    }

    /// Advance crop growth, water consumption, rain/sprinkler refill, and UV state by `dt` seconds.
    pub fn step(&mut self, dt: f32, sun_is_up: bool, is_raining: bool) {
        let dt = dt.max(0.0);
        if dt <= 0.0 {
            return;
        }
        let uv_ok = (self.sky_exposed && sun_is_up) || self.uv_lamp_active;
        for slot in &mut self.slots {
            if slot.crop_name.is_none() || slot.is_decayed {
                continue;
            }
            slot.has_uv = uv_ok;
            slot.is_watered_via_sprinkler = self.sprinkler_active;

            if is_raining && self.sky_exposed {
                slot.water = (slot.water + HEAVY_RAIN_INTENSITY * 0.5 * dt).min(MAX_STORAGE);
            }
            if self.sprinkler_active {
                slot.water = (slot.water + 4.0 * dt).min(MAX_STORAGE);
            }

            if slot.is_mature || slot.is_sick {
                continue;
            }

            if slot.water > 0.0 && slot.has_uv {
                let speed = if slot.fertilizer > 0.0 {
                    GROWING_INTERVAL_S / FERTILIZER_INTERVAL_MULT
                } else {
                    1.0
                };
                slot.growth_progress_s =
                    (slot.growth_progress_s + dt * speed).min(slot.growth_duration_s);
                slot.water = (slot.water - 1.0 * dt).max(0.0);
                if slot.fertilizer > 0.0 {
                    slot.fertilizer = (slot.fertilizer - 0.5 * dt).max(0.0);
                }

                let frac = slot.growth_fraction();
                if frac >= 1.0 - 1e-4 {
                    slot.is_mature = true;
                    slot.stage = CropStage::Mature;
                } else if frac >= 0.66 {
                    slot.stage = CropStage::Flowering;
                } else if frac >= 0.33 {
                    slot.stage = CropStage::Sprout;
                } else {
                    slot.stage = CropStage::Seedling;
                }
            }
        }
    }

    /// Harvest a mature crop slot, resetting it to empty and returning `(crop_name, quality)`.
    pub fn harvest_slot(&mut self, slot_idx: usize) -> Option<(String, QualityTier)> {
        let slot = self.slots.get_mut(slot_idx)?;
        if !slot.is_mature || slot.is_decayed {
            return None;
        }
        let name = slot.crop_name.take()?;
        let quality = slot.quality;
        *slot = CropSlotState::default();
        Some((name, quality))
    }

    /// Synchronize plot state from an authoritative `oxide_mst::farming::FarmPlot`.
    pub fn sync_from_oxide_plot(&mut self, plot: &FarmPlot, registry: &MstRegistry) {
        self.plot_id = plot.id;
        self.size = plot.size;
        self.sky_exposed = plot.sky_exposed;
        self.slots
            .resize_with(plot.sockets.len(), CropSlotState::default);
        for (dst, src_opt) in self.slots.iter_mut().zip(plot.sockets.iter()) {
            if let Some(src) = src_opt {
                let def = registry.crop(src.crop_id);
                let crop_name =
                    def.map_or_else(|| format!("Crop_{}", src.crop_id.0), |d| d.name.clone());
                let growth_duration_s = def.map_or(60.0, |d| {
                    if src.regrowing {
                        d.regrow_time_s.max(1.0)
                    } else {
                        d.growth_time_s.max(1.0)
                    }
                });
                let stage = if src.is_decayed {
                    CropStage::Decayed
                } else if src.is_mature {
                    CropStage::Mature
                } else {
                    match src.stage {
                        0 => CropStage::Seedling,
                        1 => CropStage::Sprout,
                        _ => CropStage::Flowering,
                    }
                };
                *dst = CropSlotState {
                    crop_name: Some(crop_name),
                    stage,
                    growth_progress_s: src.growth_progress_s,
                    growth_duration_s,
                    water: src.water,
                    fertilizer: src.fertilizer,
                    has_uv: src.has_uv,
                    is_watered_via_sprinkler: src.is_watered_via_sprinkler,
                    is_sick: src.is_sick,
                    is_decayed: src.is_decayed,
                    is_mature: src.is_mature,
                    quality: src.quality,
                };
            } else {
                *dst = CropSlotState::default();
            }
        }
    }

    /// Render the crop growth, hydration, and action card in `egui`.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Option<FarmUiAction> {
        let mut action = None;
        oxide_panel_frame().show(ui, |ui| {
            ui.set_width(340.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(format!("Farm Plot #{} ({:?})", self.plot_id, self.size))
                        .font(FontId::proportional(14.5))
                        .color(OXIDE_TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let badges = format!(
                        "{}{}",
                        if self.sprinkler_active {
                            "Sprinkler "
                        } else {
                            ""
                        },
                        if self.sky_exposed || self.uv_lamp_active {
                            "UV OK"
                        } else {
                            "Low UV"
                        }
                    );
                    ui.label(
                        egui::RichText::new(badges)
                            .font(FontId::proportional(11.0))
                            .color(OXIDE_ACCENT_BRIGHT),
                    );
                });
            });
            ui.add_space(6.0);

            for (idx, slot) in self.slots.iter().enumerate() {
                egui::Frame::NONE
                    .fill(OXIDE_BG_SURFACE)
                    .stroke(Stroke::new(1.0, OXIDE_BORDER_MUTED))
                    .corner_radius(CornerRadius::same(6))
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        let title = slot.crop_name.as_deref().unwrap_or("Empty Socket");
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("Slot {}: {title}", idx + 1))
                                    .font(FontId::proportional(12.5))
                                    .color(OXIDE_TEXT_PRIMARY),
                            );
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    let status_col = if slot.is_decayed || slot.is_sick {
                                        OXIDE_ACCENT_CRIMSON
                                    } else if slot.is_mature {
                                        OXIDE_ACCENT_AMBER
                                    } else {
                                        OXIDE_TEXT_MUTED
                                    };
                                    let state_lbl = if slot.is_sick {
                                        "Sick"
                                    } else {
                                        slot.stage.label()
                                    };
                                    ui.label(
                                        egui::RichText::new(state_lbl)
                                            .font(FontId::proportional(11.0))
                                            .color(status_col),
                                    );
                                },
                            );
                        });

                        if slot.crop_name.is_some() {
                            draw_progress_meter(
                                ui,
                                "Growth",
                                slot.growth_fraction(),
                                OXIDE_ACCENT_EMERALD,
                            );
                            draw_progress_meter(
                                ui,
                                "Moisture",
                                slot.water / MAX_STORAGE,
                                OXIDE_ACCENT_SKY,
                            );
                            draw_progress_meter(
                                ui,
                                "Fertilizer",
                                slot.fertilizer / MAX_STORAGE,
                                OXIDE_ACCENT_AMBER,
                            );
                        }

                        ui.horizontal(|ui| {
                            if slot.crop_name.is_none() || slot.is_decayed {
                                if ui.small_button("Plant").clicked() {
                                    action = Some(FarmUiAction::Plant {
                                        plot_id: self.plot_id,
                                        slot_idx: idx,
                                    });
                                }
                            } else {
                                if ui.small_button("Water").clicked() {
                                    action = Some(FarmUiAction::Water {
                                        plot_id: self.plot_id,
                                        slot_idx: idx,
                                    });
                                }
                                if ui.small_button("Fertilize").clicked() {
                                    action = Some(FarmUiAction::Fertilize {
                                        plot_id: self.plot_id,
                                        slot_idx: idx,
                                    });
                                }
                                if slot.is_sick && ui.small_button("Cure").clicked() {
                                    action = Some(FarmUiAction::Cure {
                                        plot_id: self.plot_id,
                                        slot_idx: idx,
                                    });
                                }
                                if slot.is_mature && ui.small_button("Harvest").clicked() {
                                    action = Some(FarmUiAction::Harvest {
                                        plot_id: self.plot_id,
                                        slot_idx: idx,
                                    });
                                }
                            }
                        });
                    });
                ui.add_space(4.0);
            }
        });

        // Apply optimistic local feedback for Water/Fertilize/Cure clicks when self-driven.
        if let Some(act) = action {
            match act {
                FarmUiAction::Water { slot_idx, .. } => self.water_slot(slot_idx, WATER_ADD),
                FarmUiAction::Fertilize { slot_idx, .. } => {
                    self.fertilize_slot(slot_idx, FERTILIZER_ADD)
                }
                FarmUiAction::Cure { slot_idx, .. } => self.cure_slot(slot_idx),
                FarmUiAction::Plant { .. } | FarmUiAction::Harvest { .. } => {}
            }
        }
        action
    }
}

// ============================================================================
// 3C. Multiplayer Lobby Panel (`Oxide Network`)
// ============================================================================

pub const DEFAULT_LAN_PLAYERS: u32 = 8;
pub const MAX_LAN_PLAYERS: u32 = 16;

/// Current page in the Oxide LAN panel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LobbyMode {
    #[default]
    Browser,
    HostConfig,
    Connected,
}

/// A socket that is connecting has no admitted player or roster yet.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LobbyConnection {
    #[default]
    Idle,
    Joining(String),
    Connected(String),
}

/// Actions emitted by the Oxide LAN panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LobbyAction {
    HostSession {
        session_name: String,
        bind_addr: String,
        max_players: u32,
    },
    DirectJoin {
        address: String,
        player_name: String,
    },
    Disconnect,
    Close,
}

/// LAN host configuration, direct join, and the live session roster.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LobbyPanelState {
    pub open: bool,
    pub mode: LobbyMode,
    pub connection: LobbyConnection,
    pub player_name: String,
    pub host_session_name: String,
    pub host_bind_addr: String,
    pub join_addr: String,
    pub max_players: u32,
    pub status_message: String,
    pub connected_peers: Vec<String>,
    pub active_host_addr: Option<String>,
    pub active_session_name: String,
    pub active_max_players: u32,
}

impl Default for LobbyPanelState {
    fn default() -> Self {
        Self::new()
    }
}

impl LobbyPanelState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            open: false,
            mode: LobbyMode::Browser,
            connection: LobbyConnection::Idle,
            player_name: "Explorer".to_string(),
            host_session_name: "Oxide Island".to_string(),
            host_bind_addr: "0.0.0.0:24700".to_string(),
            join_addr: "127.0.0.1:24700".to_string(),
            max_players: DEFAULT_LAN_PLAYERS,
            status_message: "Ready to host or join on a local network".to_string(),
            connected_peers: Vec::new(),
            active_host_addr: None,
            active_session_name: String::new(),
            active_max_players: 0,
        }
    }

    pub fn begin_join(&mut self, address: String) {
        self.status_message = format!("Connecting to {address}…");
        self.connection = LobbyConnection::Joining(address);
        self.mode = LobbyMode::Connected;
        self.connected_peers.clear();
        self.active_session_name.clear();
        self.active_max_players = 0;
        self.active_host_addr = None;
    }

    pub fn show_admitted_session(
        &mut self,
        name: String,
        max_players: u32,
        callsigns: Vec<String>,
    ) {
        if let LobbyConnection::Joining(address) = &self.connection {
            self.status_message = format!("Joined {name}");
            self.connection = LobbyConnection::Connected(address.clone());
            self.mode = LobbyMode::Connected;
            self.open = false;
        }
        if matches!(self.connection, LobbyConnection::Connected(_)) {
            self.active_session_name = name;
            self.active_max_players = max_players;
            self.connected_peers = callsigns;
        }
    }

    pub fn disconnect(&mut self, message: String) {
        self.mode = LobbyMode::Browser;
        self.connection = LobbyConnection::Idle;
        self.connected_peers.clear();
        self.active_session_name.clear();
        self.active_max_players = 0;
        self.active_host_addr = None;
        self.status_message = message;
    }

    /// Render the Oxide LAN connection controls and current player list.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> Option<LobbyAction> {
        let mut action = None;
        oxide_panel_frame().show(ui, |ui| {
            ui.set_width(390.0);
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new("Oxide Network")
                        .font(FontId::proportional(17.0))
                        .color(OXIDE_TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Close").clicked() {
                        self.open = false;
                        action = Some(LobbyAction::Close);
                    }
                });
            });
            ui.label(
                egui::RichText::new(&self.status_message)
                    .font(FontId::proportional(11.0))
                    .color(OXIDE_ACCENT_AMBER),
            );
            ui.add_space(6.0);

            if self.connection == LobbyConnection::Idle {
                ui.horizontal(|ui| {
                    for (mode, label) in [
                        (LobbyMode::Browser, "Direct Join"),
                        (LobbyMode::HostConfig, "Host Session"),
                    ] {
                        ui.selectable_value(&mut self.mode, mode, label);
                    }
                });
                ui.separator();
                ui.horizontal(|ui| {
                    ui.label("Callsign");
                    ui.text_edit_singleline(&mut self.player_name);
                });
            }

            match self.mode {
                LobbyMode::Browser => {
                    ui.horizontal(|ui| {
                        ui.label("Host IP and port");
                        ui.text_edit_singleline(&mut self.join_addr);
                        if ui.button("Connect").clicked() {
                            action = Some(LobbyAction::DirectJoin {
                                address: self.join_addr.clone(),
                                player_name: self.player_name.clone(),
                            });
                        }
                    });
                }
                LobbyMode::HostConfig => {
                    ui.horizontal(|ui| {
                        ui.label("Session name");
                        ui.text_edit_singleline(&mut self.host_session_name);
                    });
                    ui.horizontal(|ui| {
                        ui.label("Listen IP and port");
                        ui.text_edit_singleline(&mut self.host_bind_addr);
                    });
                    ui.add(
                        egui::Slider::new(&mut self.max_players, 1..=MAX_LAN_PLAYERS)
                            .text("Max players"),
                    );
                    ui.add_space(6.0);
                    if ui.button("Host Session").clicked() {
                        action = Some(LobbyAction::HostSession {
                            session_name: self.host_session_name.clone(),
                            bind_addr: self.host_bind_addr.clone(),
                            max_players: self.max_players,
                        });
                    }
                }
                LobbyMode::Connected => {
                    if let LobbyConnection::Connected(address) = &self.connection {
                        ui.label(
                            egui::RichText::new(format!(
                                "{} • {}/{} players",
                                self.active_session_name,
                                self.connected_peers.len(),
                                self.active_max_players,
                            ))
                            .font(FontId::proportional(12.5))
                            .color(OXIDE_ACCENT_BRIGHT),
                        );
                        if let Some(bind) = &self.active_host_addr {
                            ui.label(format!("Listening on {bind}"));
                        } else {
                            ui.label(address);
                        }
                        for peer in &self.connected_peers {
                            ui.label(peer);
                        }
                    }
                    let button = if matches!(self.connection, LobbyConnection::Joining(_)) {
                        "Cancel Join"
                    } else {
                        "Disconnect"
                    };
                    if ui.button(button).clicked() {
                        action = Some(LobbyAction::Disconnect);
                    }
                }
            }
        });
        action
    }
}

// ============================================================================
// 4. Creature Combat & Elemental Status Bridge
// ============================================================================

/// Perfect parry timing window from block start (`0.22 s`).
pub const PARRY_WINDOW_S: f32 = 0.22;
/// Invulnerability duration granted by a dodge roll (`0.35 s`).
pub const DODGE_IFRAME_S: f32 = 0.35;
/// Cooldown between consecutive dodge rolls (`0.50 s`).
pub const DODGE_COOLDOWN_S: f32 = 0.50;
/// Stamina cost per dodge roll (`18.0`).
pub const DODGE_STAMINA_COST: f32 = 18.0;
/// Chip damage fraction taken on regular (non-parry) block (`0.25`).
pub const BLOCK_CHIP_MULTIPLIER: f32 = 0.25;
/// Stagger duration inflicted on a creature when parried (`1.60 s`).
pub const PARRY_STAGGER_DURATION_S: f32 = 1.60;
/// Default creature target-lock radius (`20.0 m`).
pub const DEFAULT_TARGET_LOCK_RANGE_M: f32 = 20.0;

/// Four elemental combat statuses tracked across players and island creatures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ElementalStatus {
    Burn,
    Frost,
    Shock,
    Poison,
}

impl ElementalStatus {
    /// All elemental status variants in canonical order.
    pub const ALL: [Self; 4] = [Self::Burn, Self::Frost, Self::Shock, Self::Poison];

    /// Player-visible status name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Burn => "Burn",
            Self::Frost => "Frost",
            Self::Shock => "Shock",
            Self::Poison => "Poison",
        }
    }

    /// Compact HUD badge tag.
    #[must_use]
    pub const fn short_code(self) -> &'static str {
        match self {
            Self::Burn => "BRN",
            Self::Frost => "FRS",
            Self::Shock => "SHK",
            Self::Poison => "PSN",
        }
    }

    /// Accent color for UI status badges.
    #[must_use]
    pub const fn color(self) -> Color32 {
        match self {
            Self::Burn => Color32::from_rgb(242, 114, 56),
            Self::Frost => Color32::from_rgb(104, 206, 245),
            Self::Shock => Color32::from_rgb(246, 218, 92),
            Self::Poison => Color32::from_rgb(122, 216, 98),
        }
    }

    /// Default status duration in seconds.
    #[must_use]
    pub const fn default_duration_s(self) -> f32 {
        match self {
            Self::Burn => 5.0,
            Self::Frost => 6.0,
            Self::Shock => 4.0,
            Self::Poison => 8.0,
        }
    }

    /// Discrete tick interval in seconds between elemental damage pulses.
    #[must_use]
    pub const fn tick_interval_s(self) -> f32 {
        match self {
            Self::Burn => 0.5,
            Self::Frost => 1.0,
            Self::Shock => 0.5,
            Self::Poison => 1.0,
        }
    }

    /// Damage per second per stack applied at discrete ticks.
    #[must_use]
    pub const fn dps_per_stack(self) -> f32 {
        match self {
            Self::Burn => 6.0,
            Self::Frost => 2.0,
            Self::Shock => 5.0,
            Self::Poison => 4.5,
        }
    }

    /// Movement speed multiplier while active (`Frost` chills to `0.65×`).
    #[must_use]
    pub const fn speed_multiplier(self) -> f32 {
        match self {
            Self::Frost => 0.65,
            _ => 1.0,
        }
    }
}

/// Active instance of an [`ElementalStatus`] on a combatant.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ActiveElementalStatus {
    pub kind: ElementalStatus,
    pub stacks: u8,
    pub remaining_s: f32,
    pub duration_s: f32,
    pub tick_accum_s: f32,
}

impl ActiveElementalStatus {
    fn new(kind: ElementalStatus, duration_s: f32) -> Self {
        let dur = duration_s.max(0.1);
        Self {
            kind,
            stacks: 1,
            remaining_s: dur,
            duration_s: dur,
            tick_accum_s: 0.0,
        }
    }

    /// Advance this status by `dt` seconds and return discrete pulse damage emitted this step.
    fn step(&mut self, dt: f32) -> f32 {
        let active_dt = dt.min(self.remaining_s).max(0.0);
        self.remaining_s = (self.remaining_s - dt).max(0.0);
        self.tick_accum_s += active_dt;

        let interval = self.kind.tick_interval_s();
        let mut dmg = 0.0_f32;
        while self.tick_accum_s + 1e-5 >= interval {
            self.tick_accum_s = (self.tick_accum_s - interval).max(0.0);
            dmg += self.kind.dps_per_stack() * interval * f32::from(self.stacks.max(1));
        }
        dmg
    }
}

/// Result of resolving an incoming creature strike against guard / parry / dodge windows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IncomingAttackOutcome {
    Hit { damage_taken: f32 },
    Blocked { damage_taken: f32 },
    Parried { stagger_duration_s: f32 },
    Dodged,
}

/// Read-only creature snapshot consumed by target-lock and HUD overlay rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct CreatureTargetSnapshot {
    pub id: u64,
    pub name: String,
    pub position: [f32; 3],
    pub hp: f32,
    pub max_hp: f32,
    pub hostile: bool,
    pub stagger_remaining_s: f32,
    pub statuses: Vec<ActiveElementalStatus>,
}

/// Summary returned from [`CombatStatusState::step`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CombatStepReport {
    pub player_dot_damage: f32,
    pub creature_dot_damage: Vec<(u64, f32)>,
    pub player_speed_multiplier: f32,
    pub expired_staggers: Vec<u64>,
}

/// Unified combat defense window, creature stagger, target-lock, and elemental status bridge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CombatStatusState {
    pub block_held: bool,
    pub parry_window_remaining_s: f32,
    pub dodge_iframe_remaining_s: f32,
    pub dodge_cooldown_remaining_s: f32,
    pub target_lock: TargetLockState,
    pub player_statuses: Vec<ActiveElementalStatus>,
    pub creature_staggers: BTreeMap<u64, f32>,
    pub creature_statuses: BTreeMap<u64, Vec<ActiveElementalStatus>>,
    pub combat_banner: Option<(String, f32)>,
    pub parries_landed: u32,
    pub dodges_landed: u32,
}

impl Default for CombatStatusState {
    fn default() -> Self {
        Self::new()
    }
}

impl CombatStatusState {
    /// Construct a fresh combat & status bridge with `20.0 m` target-lock cone.
    #[must_use]
    pub fn new() -> Self {
        Self {
            block_held: false,
            parry_window_remaining_s: 0.0,
            dodge_iframe_remaining_s: 0.0,
            dodge_cooldown_remaining_s: 0.0,
            target_lock: TargetLockState {
                locked_target: None,
                max_range_m: DEFAULT_TARGET_LOCK_RANGE_M,
                max_angle_deg: 55.0,
            },
            player_statuses: Vec::new(),
            creature_staggers: BTreeMap::new(),
            creature_statuses: BTreeMap::new(),
            combat_banner: None,
            parries_landed: 0,
            dodges_landed: 0,
        }
    }

    /// Begin holding guard, opening the `0.22 s` perfect parry window on fresh press.
    pub fn begin_block(&mut self) {
        if !self.block_held {
            self.block_held = true;
            self.parry_window_remaining_s = PARRY_WINDOW_S;
        }
    }

    /// Release guard, closing any active parry window.
    pub fn end_block(&mut self) {
        self.block_held = false;
        self.parry_window_remaining_s = 0.0;
    }

    /// True while guarding inside the `0.22 s` perfect parry timing window.
    #[inline]
    #[must_use]
    pub fn is_parry_active(&self) -> bool {
        self.block_held && self.parry_window_remaining_s > 0.0
    }

    /// Attempt to trigger a dodge roll consuming [`DODGE_STAMINA_COST`], granting `0.35 s` i-frames.
    pub fn trigger_dodge(&mut self, stamina: &mut f32) -> bool {
        if self.dodge_cooldown_remaining_s > 0.0 || *stamina < DODGE_STAMINA_COST {
            return false;
        }
        *stamina = (*stamina - DODGE_STAMINA_COST).max(0.0);
        self.trigger_dodge_unconditional();
        true
    }

    /// Activate `0.35 s` dodge i-frames directly (used when stamina was already deducted).
    pub fn trigger_dodge_unconditional(&mut self) {
        self.dodge_iframe_remaining_s = DODGE_IFRAME_S;
        self.dodge_cooldown_remaining_s = DODGE_COOLDOWN_S;
    }

    /// True while the player is protected by dodge roll invulnerability frames (`0.35 s`).
    #[inline]
    #[must_use]
    pub fn is_invulnerable(&self) -> bool {
        self.dodge_iframe_remaining_s > 0.0
    }

    /// Apply or stack an [`ElementalStatus`] onto the player (up to 3 stacks).
    pub fn apply_player_status(&mut self, kind: ElementalStatus, duration_s: Option<f32>) {
        Self::apply_status_to_vec(&mut self.player_statuses, kind, duration_s);
    }

    /// Apply or stack an [`ElementalStatus`] onto creature `creature_id` (up to 3 stacks).
    pub fn apply_creature_status(
        &mut self,
        creature_id: u64,
        kind: ElementalStatus,
        duration_s: Option<f32>,
    ) {
        let list = self.creature_statuses.entry(creature_id).or_default();
        Self::apply_status_to_vec(list, kind, duration_s);
    }

    fn apply_status_to_vec(
        list: &mut Vec<ActiveElementalStatus>,
        kind: ElementalStatus,
        duration_s: Option<f32>,
    ) {
        let dur = duration_s
            .unwrap_or_else(|| kind.default_duration_s())
            .max(0.1);
        if let Some(existing) = list.iter_mut().find(|s| s.kind == kind) {
            existing.stacks = existing.stacks.saturating_add(1).min(3);
            existing.remaining_s = existing.remaining_s.max(dur);
            existing.duration_s = existing.duration_s.max(dur);
        } else {
            list.push(ActiveElementalStatus::new(kind, dur));
        }
    }

    /// True if `creature_id` is currently staggered from a perfect parry or shock burst.
    #[inline]
    #[must_use]
    pub fn is_creature_staggered(&self, creature_id: u64) -> bool {
        self.creature_stagger_remaining(creature_id) > 0.0
    }

    /// Remaining stagger duration in seconds for `creature_id`.
    #[inline]
    #[must_use]
    pub fn creature_stagger_remaining(&self, creature_id: u64) -> f32 {
        self.creature_staggers
            .get(&creature_id)
            .copied()
            .unwrap_or(0.0)
    }

    /// Resolve an incoming creature attack against active dodge i-frames (`0.35 s`),
    /// perfect parry window (`0.22 s`), or held guard.
    pub fn resolve_incoming_hit(
        &mut self,
        attacker_id: u64,
        attacker_name: &str,
        raw_damage: f32,
        element: Option<ElementalStatus>,
    ) -> IncomingAttackOutcome {
        let dmg = raw_damage.max(0.0);
        if self.is_invulnerable() {
            self.dodges_landed += 1;
            self.combat_banner = Some(("DODGED (I-Frames)".to_string(), 1.4));
            return IncomingAttackOutcome::Dodged;
        }
        if self.is_parry_active() {
            self.parries_landed += 1;
            self.parry_window_remaining_s = 0.0;
            self.creature_staggers
                .insert(attacker_id, PARRY_STAGGER_DURATION_S);
            self.combat_banner = Some((format!("PERFECT PARRY — {attacker_name} Staggered!"), 1.8));
            return IncomingAttackOutcome::Parried {
                stagger_duration_s: PARRY_STAGGER_DURATION_S,
            };
        }
        if self.block_held {
            let chip = dmg * BLOCK_CHIP_MULTIPLIER;
            if let Some(el) = element {
                self.apply_player_status(el, Some(el.default_duration_s() * 0.5));
            }
            self.combat_banner = Some((format!("Blocked (-{chip:.0} HP)"), 1.2));
            return IncomingAttackOutcome::Blocked { damage_taken: chip };
        }
        if let Some(el) = element {
            self.apply_player_status(el, None);
        }
        self.combat_banner = Some((format!("Hit by {attacker_name} (-{dmg:.0} HP)"), 1.2));
        IncomingAttackOutcome::Hit { damage_taken: dmg }
    }

    /// Toggle target lock on the nearest alive creature in the camera forward cone (`20.0 m`).
    pub fn toggle_target_lock(
        &mut self,
        origin: [f32; 3],
        forward: [f32; 3],
        candidates: &[CreatureTargetSnapshot],
    ) -> Option<u64> {
        if self.target_lock.locked_target.is_some() {
            self.target_lock.unlock();
            return None;
        }
        let converted: Vec<TargetCandidate> = candidates
            .iter()
            .map(|c| TargetCandidate {
                id: PersistentActorId(c.id as u32),
                position: c.position,
                alive: c.hp > 0.0,
            })
            .collect();
        self.target_lock
            .acquire_nearest(origin, forward, &converted)
            .map(|id| u64::from(id.0))
    }

    /// Validate active lock, clearing if dead or beyond `max_range_m`.
    pub fn validate_target_lock(
        &mut self,
        origin: [f32; 3],
        candidates: &[CreatureTargetSnapshot],
    ) -> bool {
        let converted: Vec<TargetCandidate> = candidates
            .iter()
            .map(|c| TargetCandidate {
                id: PersistentActorId(c.id as u32),
                position: c.position,
                alive: c.hp > 0.0,
            })
            .collect();
        self.target_lock.validate_or_break(origin, &converted)
    }

    /// Currently locked creature ID, if any.
    #[inline]
    #[must_use]
    pub fn locked_target_id(&self) -> Option<u64> {
        self.target_lock.locked_target.map(|id| u64::from(id.0))
    }

    /// Current player movement speed multiplier accounting for active `Frost` chill.
    #[must_use]
    pub fn player_speed_multiplier(&self) -> f32 {
        self.player_statuses
            .iter()
            .map(|s| s.kind.speed_multiplier())
            .fold(1.0_f32, f32::min)
    }

    /// Step all defense timers, creature staggers, and discrete elemental status ticks.
    pub fn step(&mut self, dt: f32) -> CombatStepReport {
        let dt = dt.max(0.0);
        let mut report = CombatStepReport {
            player_speed_multiplier: 1.0,
            ..CombatStepReport::default()
        };
        if dt <= 0.0 {
            report.player_speed_multiplier = self.player_speed_multiplier();
            return report;
        }

        if self.parry_window_remaining_s > 0.0 {
            self.parry_window_remaining_s = (self.parry_window_remaining_s - dt).max(0.0);
        }
        if self.dodge_iframe_remaining_s > 0.0 {
            self.dodge_iframe_remaining_s = (self.dodge_iframe_remaining_s - dt).max(0.0);
        }
        if self.dodge_cooldown_remaining_s > 0.0 {
            self.dodge_cooldown_remaining_s = (self.dodge_cooldown_remaining_s - dt).max(0.0);
        }
        if let Some((_, ttl)) = &mut self.combat_banner {
            *ttl -= dt;
            if *ttl <= 0.0 {
                self.combat_banner = None;
            }
        }

        // Step creature staggers
        let mut expired = Vec::new();
        for (&cid, rem) in &mut self.creature_staggers {
            *rem = (*rem - dt).max(0.0);
            if *rem <= 0.0 {
                expired.push(cid);
            }
        }
        for cid in &expired {
            self.creature_staggers.remove(cid);
        }
        report.expired_staggers = expired;

        // Step player elemental statuses
        for status in &mut self.player_statuses {
            report.player_dot_damage += status.step(dt);
        }
        self.player_statuses.retain(|s| s.remaining_s > 0.0);

        // Step creature elemental statuses
        let mut empty_creatures = Vec::new();
        for (&cid, statuses) in &mut self.creature_statuses {
            let mut dmg = 0.0_f32;
            for status in statuses.iter_mut() {
                dmg += status.step(dt);
            }
            statuses.retain(|s| s.remaining_s > 0.0);
            if dmg > 0.0 {
                report.creature_dot_damage.push((cid, dmg));
            }
            if statuses.is_empty() {
                empty_creatures.push(cid);
            }
        }
        for cid in empty_creatures {
            self.creature_statuses.remove(&cid);
        }

        report.player_speed_multiplier = self.player_speed_multiplier();
        report
    }

    /// Render active combat defense meters, elemental status chips, target lock nameplate,
    /// and combat feed banner onto the Oxide HUD `egui` overlay.
    pub fn render_hud_overlay(
        &self,
        ui: &mut egui::Ui,
        rect: Rect,
        targets: &[CreatureTargetSnapshot],
    ) {
        let painter = ui.painter();

        // Top-center locked creature nameplate
        if let Some(locked_id) = self.locked_target_id()
            && let Some(target) = targets.iter().find(|t| t.id == locked_id && t.hp > 0.0)
        {
            let bar_rect =
                Rect::from_center_size(pos2(rect.center().x, rect.top() + 44.0), vec2(280.0, 50.0));
            painter.rect_filled(bar_rect, 8.0, OXIDE_BG_PANEL);
            painter.rect_stroke(
                bar_rect,
                8.0,
                Stroke::new(1.3, OXIDE_ACCENT_EMERALD),
                StrokeKind::Inside,
            );
            let stagger_s = self
                .creature_stagger_remaining(target.id)
                .max(target.stagger_remaining_s);
            let title = if stagger_s > 0.0 {
                format!("{}  [STAGGERED {:.1}s]", target.name, stagger_s)
            } else {
                target.name.clone()
            };
            painter.text(
                pos2(bar_rect.left() + 10.0, bar_rect.top() + 12.0),
                Align2::LEFT_CENTER,
                title,
                FontId::proportional(12.5),
                if stagger_s > 0.0 {
                    OXIDE_ACCENT_AMBER
                } else {
                    OXIDE_TEXT_PRIMARY
                },
            );
            let hp_frac = (target.hp / target.max_hp.max(1.0)).clamp(0.0, 1.0);
            let hp_bg = Rect::from_min_size(
                pos2(bar_rect.left() + 10.0, bar_rect.top() + 25.0),
                vec2(260.0, 10.0),
            );
            painter.rect_filled(hp_bg, 3.0, OXIDE_BG_CELL);
            painter.rect_filled(
                Rect::from_min_size(hp_bg.min, vec2(hp_bg.width() * hp_frac, hp_bg.height())),
                3.0,
                OXIDE_ACCENT_CRIMSON,
            );

            // Target elemental chips
            let statuses = self
                .creature_statuses
                .get(&target.id)
                .map(Vec::as_slice)
                .unwrap_or(&target.statuses);
            for (i, st) in statuses.iter().enumerate() {
                let chip = Rect::from_min_size(
                    pos2(
                        bar_rect.left() + 10.0 + i as f32 * 64.0,
                        bar_rect.bottom() + 4.0,
                    ),
                    vec2(58.0, 16.0),
                );
                painter.rect_filled(chip, 4.0, OXIDE_BG_PANEL);
                painter.rect_stroke(
                    chip,
                    4.0,
                    Stroke::new(1.0, st.kind.color()),
                    StrokeKind::Inside,
                );
                painter.text(
                    chip.center(),
                    Align2::CENTER_CENTER,
                    format!("{} x{}", st.kind.short_code(), st.stacks),
                    FontId::proportional(9.5),
                    st.kind.color(),
                );
            }
        }

        // Bottom-left combat timing pills (above vitals box)
        let status_origin = pos2(rect.left() + 20.0, rect.bottom() - 166.0);
        if self.is_invulnerable() || self.block_held {
            let pill = Rect::from_min_size(status_origin, vec2(228.0, 26.0));
            let (label, frac, col) = if self.is_invulnerable() {
                (
                    format!("DODGE I-FRAMES ({:.2}s)", self.dodge_iframe_remaining_s),
                    self.dodge_iframe_remaining_s / DODGE_IFRAME_S,
                    OXIDE_ACCENT_SKY,
                )
            } else if self.is_parry_active() {
                (
                    format!("PARRY WINDOW ({:.2}s)", self.parry_window_remaining_s),
                    self.parry_window_remaining_s / PARRY_WINDOW_S,
                    OXIDE_ACCENT_AMBER,
                )
            } else {
                ("GUARDING".to_string(), 1.0, OXIDE_ACCENT_EMERALD)
            };
            painter.rect_filled(pill, 6.0, OXIDE_BG_PANEL);
            painter.rect_filled(
                Rect::from_min_size(
                    pill.min,
                    vec2(pill.width() * frac.clamp(0.0, 1.0), pill.height()),
                ),
                6.0,
                col.linear_multiply(0.32),
            );
            painter.rect_stroke(pill, 6.0, Stroke::new(1.2, col), StrokeKind::Inside);
            painter.text(
                pill.center(),
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(11.0),
                OXIDE_TEXT_PRIMARY,
            );
        }

        // Active player elemental status chips
        for (idx, st) in self.player_statuses.iter().enumerate() {
            let chip = Rect::from_min_size(
                pos2(
                    rect.left() + 20.0 + idx as f32 * 76.0,
                    rect.bottom() - 196.0,
                ),
                vec2(70.0, 22.0),
            );
            painter.rect_filled(chip, 5.0, OXIDE_BG_PANEL);
            painter.rect_stroke(
                chip,
                5.0,
                Stroke::new(1.2, st.kind.color()),
                StrokeKind::Inside,
            );
            painter.text(
                chip.center(),
                Align2::CENTER_CENTER,
                format!("{} {:.1}s", st.kind.short_code(), st.remaining_s),
                FontId::proportional(10.0),
                st.kind.color(),
            );
        }

        // Combat event banner
        if let Some((banner, _)) = &self.combat_banner {
            let b_rect =
                Rect::from_center_size(pos2(rect.center().x, rect.top() + 92.0), vec2(300.0, 26.0));
            painter.rect_filled(b_rect, 6.0, OXIDE_BG_PANEL);
            painter.rect_stroke(
                b_rect,
                6.0,
                Stroke::new(1.0, OXIDE_ACCENT_AMBER),
                StrokeKind::Inside,
            );
            painter.text(
                b_rect.center(),
                Align2::CENTER_CENTER,
                banner,
                FontId::proportional(12.0),
                OXIDE_ACCENT_AMBER,
            );
        }
    }
}

fn draw_progress_meter(ui: &mut egui::Ui, label: &str, frac: f32, color: Color32) {
    let f = frac.clamp(0.0, 1.0);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(format!("{label}: {:>3.0}%", f * 100.0))
                .font(FontId::proportional(10.5))
                .color(OXIDE_TEXT_MUTED),
        );
        let (bar_rect, _) = ui.allocate_exact_size(vec2(170.0, 10.0), Sense::hover());
        let painter = ui.painter();
        painter.rect_filled(bar_rect, 3.0, OXIDE_BG_CELL);
        painter.rect_filled(
            Rect::from_min_size(bar_rect.min, vec2(bar_rect.width() * f, bar_rect.height())),
            3.0,
            color,
        );
    });
}

/// Returns all static player-visible surface strings declared in `combat_ui.rs`
/// for automated brand-hygiene auditing.
#[must_use]
pub fn all_ui_surface_strings() -> Vec<&'static str> {
    let mut strings = vec![
        "Backpack Grid (6×6)",
        "Pack",
        "Rotate [R]",
        "Oxide Network",
        "Direct Join",
        "Host Session",
        "Oxide Island",
        "Explorer",
        "Host IP and port",
        "Connect",
        "Host Session",
        "Listen IP and port",
        "Max players",
        "Cancel Join",
        "Disconnect",
        "Fishing",
        "Cast Line",
        "Release Cast",
        "Hold [Space / LMB] Reel",
        "Line Tension",
        "Farm Plot",
        "Plant",
        "Water",
        "Fertilize",
        "Cure",
        "Harvest",
        "GUARDING",
        "DODGE I-FRAMES",
        "PARRY WINDOW",
        "PERFECT PARRY",
    ];
    for cat in BuildCategory::ALL {
        strings.push(cat.label());
        strings.push(cat.short_code());
        strings.push(cat.cost_summary());
    }
    for el in ElementalStatus::ALL {
        strings.push(el.label());
        strings.push(el.short_code());
    }
    for st in [
        CropStage::Empty,
        CropStage::Seedling,
        CropStage::Sprout,
        CropStage::Flowering,
        CropStage::Mature,
        CropStage::Decayed,
    ] {
        strings.push(st.label());
    }
    for q in [QualityTier::Bronze, QualityTier::Silver, QualityTier::Gold] {
        strings.push(quality_label(q));
    }
    strings
}

// ============================================================================
// 5. Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fernbank_brand::audit_fernbank_surface_strings;

    #[test]
    fn jigsaw_6x6_placement_overlap_rotation_and_autopack() {
        let mut grid = JigsawGrid::new_6x6();
        assert_eq!(grid.cols, 6);
        assert_eq!(grid.rows, 6);

        // Place 2x3 rifle, 2x2 medkit, 3x1 timber plank, 1x2 bottle, and 1x1 charm.
        let rifle = JigsawItem::from_size(1, "Hunting_Rifle", "Rifle", JigsawSize::Cell2x3);
        let medkit = JigsawItem::from_size(2, "Medkit", "Medkit", JigsawSize::Cell2x2);
        let plank = JigsawItem::from_size(3, "Wooden_Plank", "Plank", JigsawSize::Cell3x1);
        let bottle = JigsawItem::from_size(4, "Water_Bottle", "Water", JigsawSize::Cell1x2);
        let charm = JigsawItem::from_size(5, "Bone_Charm", "Charm", JigsawSize::Cell1x1);

        assert_eq!(grid.place_item_at(rifle, 0, 0, false), Ok(1));
        assert_eq!(grid.place_item_at(medkit, 2, 0, false), Ok(2));

        // Overlapping at (1, 1) collides with rifle (uid 1)
        let err = grid
            .place_item_at(plank.clone(), 1, 1, false)
            .expect_err("overlapping placement must fail");
        assert!(matches!(err, JigsawError::Overlap { blocker_uid: 1, .. }));

        // Out-of-bounds at (5, 0) for 3x1 plank
        let oob = grid
            .place_item_at(plank.clone(), 5, 0, false)
            .expect_err("out-of-bounds placement must fail");
        assert!(matches!(oob, JigsawError::OutOfBounds { .. }));

        // Place plank at bottom-right (3, 5) horizontally (3x1)
        assert_eq!(grid.place_item_at(plank, 3, 5, false), Ok(3));
        // Rotating plank in place at (3, 5) becomes 1x3 -> out of bounds at row 5
        assert!(matches!(
            grid.rotate_item(3),
            Err(JigsawError::OutOfBounds { .. })
        ));

        // Place bottle (1x2) at (5, 2) -> rotating to 2x1 exceeds col 6, moving to (3, 2) rotates cleanly
        assert_eq!(grid.place_item_at(bottle, 3, 2, false), Ok(4));
        assert_eq!(grid.rotate_item(4), Ok(true));
        assert_eq!(grid.item(4).unwrap().effective_dims(), (2, 1));

        // Place 1x1 charm via auto add
        assert_eq!(grid.add_auto(charm), Ok(5));

        // Auto-pack compacts all 5 items cleanly with zero overlap
        let packed_count = grid.auto_pack();
        assert_eq!(packed_count, 5);
        let occ = grid.occupancy_matrix();
        let occupied_cells: usize = occ.iter().filter(|c| c.is_some()).count();
        // 2*3 + 2*2 + 3*1 + 1*2 + 1*1 = 6 + 4 + 3 + 2 + 1 = 16 cells
        assert_eq!(occupied_cells, 16);
    }

    #[test]
    fn radial_wheel_8_sector_angle_math_and_deadzone() {
        let deadzone = 40.0;
        // Center deadzone returns None
        assert_eq!(
            RadialBuildWheel::sector_for_offset(0.0, 0.0, deadzone),
            None
        );
        assert_eq!(
            RadialBuildWheel::sector_for_offset(12.0, -18.0, deadzone),
            None
        );

        // Exact sector center directions (clockwise from 12 o'clock: -Y)
        let r = 100.0_f32;
        for cat in BuildCategory::ALL {
            let theta = cat.center_angle_rad() - FRAC_PI_2;
            let dx = r * theta.cos();
            let dy = r * theta.sin();
            assert_eq!(
                RadialBuildWheel::sector_for_offset(dx, dy, deadzone),
                Some(cat),
                "sector center mismatch for {cat:?}"
            );
        }

        // Check boundary wrap around 0 deg (-10 deg vs +25 deg)
        let near_top_left = (-10.0_f32).to_radians() - FRAC_PI_2;
        assert_eq!(
            RadialBuildWheel::sector_for_offset(
                r * near_top_left.cos(),
                r * near_top_left.sin(),
                deadzone
            ),
            Some(BuildCategory::Foundation)
        );
        let past_boundary = 26.0_f32.to_radians() - FRAC_PI_2;
        assert_eq!(
            RadialBuildWheel::sector_for_offset(
                r * past_boundary.cos(),
                r * past_boundary.sin(),
                deadzone
            ),
            Some(BuildCategory::Wall)
        );

        // Confirm selection updates selected piece and closes wheel
        let mut wheel = RadialBuildWheel::new();
        wheel.open_wheel();
        wheel.update_hover(pos2(500.0, 500.0), pos2(500.0, 620.0)); // 6 o'clock -> Stairs
        assert_eq!(wheel.hovered, Some(BuildCategory::Stairs));
        let chosen = wheel.confirm_selection();
        assert_eq!(chosen, BuildCategory::Stairs);
        assert_eq!(wheel.selected, BuildCategory::Stairs);
        assert!(!wheel.open);
    }

    #[test]
    fn perfect_parry_dodge_iframes_and_elemental_status_ticks() {
        let mut combat = CombatStatusState::new();

        // 1. Perfect parry window (0.22 s) -> staggers attacker
        combat.begin_block();
        assert!(combat.is_parry_active());
        combat.step(0.10);
        assert!(combat.is_parry_active());
        let outcome =
            combat.resolve_incoming_hit(77, "Teuthisan", 24.0, Some(ElementalStatus::Shock));
        assert_eq!(
            outcome,
            IncomingAttackOutcome::Parried {
                stagger_duration_s: PARRY_STAGGER_DURATION_S
            }
        );
        assert!(combat.is_creature_staggered(77));
        assert!(combat.player_statuses.is_empty());

        // After 0.22 s window expires while holding block, hit becomes regular block (chip damage)
        combat.end_block();
        combat.begin_block();
        combat.step(0.25);
        assert!(!combat.is_parry_active());
        let blocked = combat.resolve_incoming_hit(77, "Teuthisan", 20.0, None);
        assert_eq!(
            blocked,
            IncomingAttackOutcome::Blocked {
                damage_taken: 20.0 * BLOCK_CHIP_MULTIPLIER
            }
        );
        combat.end_block();

        // 2. Dodge roll i-frames (0.35 s)
        let mut stamina = 50.0;
        assert!(combat.trigger_dodge(&mut stamina));
        assert!((stamina - (50.0 - DODGE_STAMINA_COST)).abs() < 1e-4);
        combat.step(0.20);
        assert!(combat.is_invulnerable());
        assert_eq!(
            combat.resolve_incoming_hit(88, "Khaimera", 30.0, Some(ElementalStatus::Burn)),
            IncomingAttackOutcome::Dodged
        );
        // After 0.35 s expires, attack lands and applies Burn
        combat.step(0.20);
        assert!(!combat.is_invulnerable());
        assert_eq!(
            combat.resolve_incoming_hit(88, "Khaimera", 30.0, Some(ElementalStatus::Burn)),
            IncomingAttackOutcome::Hit { damage_taken: 30.0 }
        );
        assert_eq!(combat.player_statuses.len(), 1);

        // 3. Elemental status ticks (Burn + Frost slow + Poison)
        combat.apply_player_status(ElementalStatus::Frost, Some(2.0));
        assert!((combat.player_speed_multiplier() - 0.65).abs() < 1e-4);
        let tick = combat.step(1.0);
        // Burn emits 2 ticks * 3.0 = 6.0, Frost emits 1 tick * 2.0 = 2.0 -> 8.0
        assert!((tick.player_dot_damage - 8.0).abs() < 1e-4);

        // 4. Target lock acquisition and validation
        let candidates = vec![
            CreatureTargetSnapshot {
                id: 77,
                name: "Teuthisan".to_string(),
                position: [0.0, 0.0, -8.0],
                hp: 120.0,
                max_hp: 140.0,
                hostile: true,
                stagger_remaining_s: 0.0,
                statuses: Vec::new(),
            },
            CreatureTargetSnapshot {
                id: 99,
                name: "Far".to_string(),
                position: [0.0, 0.0, -35.0],
                hp: 100.0,
                max_hp: 100.0,
                hostile: true,
                stagger_remaining_s: 0.0,
                statuses: Vec::new(),
            },
        ];
        assert_eq!(
            combat.toggle_target_lock([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], &candidates),
            Some(77)
        );
        assert!(combat.validate_target_lock([0.0, 0.0, 0.0], &candidates));
    }

    #[test]
    fn fishing_farming_lobby_and_egui_smoke_pass() {
        // Fishing minigame overlap + win
        let mut fish = FishingMinigame::new();
        fish.hook_fish("River Trout", "Timber Creek", 20, FishBehavior::Smooth);
        fish.fish_pos = 0.25;
        fish.fish_target = 0.25;
        fish.catch_bar_pos = 0.25;
        assert!(fish.is_overlapping());
        let mut caught = false;
        for _ in 0..300 {
            fish.set_reeling(fish.catch_bar_pos < fish.fish_pos);
            if let Some(FishingAction::CaughtFish { .. }) = fish.step(0.05) {
                caught = true;
                break;
            }
        }
        assert!(caught, "steady overlap tracking must land the hooked fish");

        // Farming plot watering + growth + harvest
        let mut plot = FarmPlotState::new(1, PlotSize::Medium, true);
        assert_eq!(plot.slots.len(), 2);
        plot.plant(0, "Tomato", 10.0).unwrap();
        plot.water_slot(0, 50.0);
        plot.step(10.0, true, false);
        assert!(plot.slots[0].is_mature);
        assert!(plot.harvest_slot(0).is_some());

        // Headless egui rendering smoke pass across all panels
        let mut grid = JigsawGrid::new_6x6();
        let _ = grid.add_auto(JigsawItem::from_size(
            1,
            "Hatchet",
            "Iron Hatchet",
            JigsawSize::Cell1x2,
        ));
        let mut wheel = RadialBuildWheel::new();
        wheel.open_wheel();
        let mut lobby = LobbyPanelState::new();
        lobby.begin_join("127.0.0.1:24700".into());
        lobby.show_admitted_session("Oxide Island".into(), 8, vec!["Explorer".into()]);
        lobby.open = true;
        let combat = CombatStatusState::new();
        let targets = vec![CreatureTargetSnapshot {
            id: 77,
            name: "Teuthisan".to_string(),
            position: [0.0, 0.0, -6.0],
            hp: 90.0,
            max_hp: 140.0,
            hostile: true,
            stagger_remaining_s: 0.8,
            statuses: vec![ActiveElementalStatus::new(ElementalStatus::Burn, 3.0)],
        }];

        let ctx = egui::Context::default();
        let raw = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280.0, 720.0))),
            ..Default::default()
        };
        let registry = MstRegistry::builtin().expect("built-in item catalog");
        let mut out = ctx.run_ui(raw, |ui| {
            let rect = ui.max_rect();
            grid.ui(ui, 42.0, &registry);
            wheel.ui(ui, rect.center());
            fish.ui(ui);
            plot.ui(ui);
            lobby.ui(ui);
            combat.render_hud_overlay(ui, rect, &targets);
        });
        assert!(!out.shapes.is_empty());
        out.textures_delta.clear();
    }

    #[test]
    fn jigsaw_swap_stacking_and_oxide_bridge_sync() {
        let mut grid = JigsawGrid::new_6x6();
        let apple_a = JigsawItem::from_size(1, "Apple", "Apple", JigsawSize::Cell1x1)
            .with_quantity(3, 10)
            .with_weight(0.2);
        let apple_b = JigsawItem::from_size(2, "Apple", "Apple", JigsawSize::Cell1x1)
            .with_quantity(4, 10)
            .with_weight(0.2);
        let uid_a = grid.add_auto(apple_a).expect("first apple stack");
        let uid_b = grid.add_auto(apple_b).expect("merges into first stack");
        assert_eq!(uid_a, uid_b);
        assert_eq!(grid.item(uid_a).unwrap().quantity, 7);

        let hatchet = JigsawItem::from_size(10, "Hatchet", "Hatchet", JigsawSize::Cell1x2);
        let uid_h = grid.place_item_at(hatchet, 2, 0, false).unwrap();
        // Move apple (1x1 at 0,0) onto hatchet (1x2 at 2,0) -> swaps only if hatchet fits at 0,0
        assert_eq!(grid.move_or_swap(uid_a, 2, 0, false), Ok(()));
        assert_eq!(
            (grid.item(uid_a).unwrap().x, grid.item(uid_a).unwrap().y),
            (2, 0)
        );
        assert_eq!(
            (grid.item(uid_h).unwrap().x, grid.item(uid_h).unwrap().y),
            (0, 0)
        );

        // Verify sync from authoritative oxide_mst JigsawContainer
        let reg = MstRegistry::builtin().expect("builtin registry");
        let mut container = JigsawContainer::player_backpack_6x6();
        let plank_id = reg.item_id("Wooden_Plank").expect("Wooden_Plank");
        container
            .add_item_auto(plank_id, 2, QualityTier::Silver, &reg)
            .unwrap();
        grid.sync_from_oxide_container(&container, &reg);
        assert_eq!(grid.to_item_counts().get("Wooden_Plank").copied(), Some(2));
    }

    #[test]
    fn fishing_tension_snap_and_lobby_join_state() {
        let mut fish = FishingMinigame::new();
        fish.hook_fish("Tuna", "Ocean", 75, FishBehavior::Dart);
        fish.fish_pos = 1.0;
        fish.fish_target = 1.0;
        fish.catch_bar_pos = 0.0;
        fish.set_reeling(false);
        assert!(!fish.is_overlapping());
        // Now hold reel while fish stays outside catch zone -> tension rises to 1.0 (snap) or progress hits 0
        fish.catch_progress = 0.9;
        fish.tension = 0.95;
        fish.set_reeling(true);
        let act = fish.step(0.5);
        assert!(matches!(
            act,
            Some(FishingAction::LineSnappedOrEscaped { .. })
        ));
        assert_eq!(fish.phase, FishingPhase::Escaped);

        let mut lobby = LobbyPanelState::new();
        lobby.open = true;
        lobby.begin_join("127.0.0.1:24700".into());
        assert!(matches!(lobby.connection, LobbyConnection::Joining(_)));
        assert!(lobby.connected_peers.is_empty());
        lobby.show_admitted_session(
            "Oxide Island".into(),
            3,
            vec!["Ranger".into(), "Forester".into()],
        );
        assert!(matches!(lobby.connection, LobbyConnection::Connected(_)));
        assert_eq!(lobby.active_max_players, 3);
        assert_eq!(lobby.connected_peers, ["Ranger", "Forester"]);
        assert!(!lobby.open);
        lobby.disconnect("Lost connection".into());
        assert_eq!(lobby.connection, LobbyConnection::Idle);
        assert!(lobby.connected_peers.is_empty());
        assert_eq!(lobby.status_message, "Lost connection");
    }

    #[test]
    fn combat_ui_zero_trademark_string_audit() {
        let surfaces = all_ui_surface_strings();
        audit_fernbank_surface_strings(&surfaces).expect(
            "All Oxide combat/survival UI surface strings must contain zero legacy brand tokens",
        );

        let full_source = include_str!("combat_ui.rs");
        let prod_source = full_source
            .split("#[cfg(test)]")
            .next()
            .unwrap_or(full_source)
            .to_ascii_lowercase();
        for forbidden in ["unreal", "ue5", "ue 5", "hyper"] {
            assert!(
                !prod_source.contains(forbidden),
                "combat_ui.rs production source must contain zero occurrences of `{forbidden}`"
            );
        }
    }
}
