//! Deterministic 2D Spatial Tetris Grid Inventory (`foreplay-rpg::spatial_grid`).
//!
//! Clean-room Rust port of `AdventurerSInventoryKit` (`BP_InventoryComponent`,
//! `BP_InventoryKitFL`, `Widget_ItemGridPanel`, `Struct_InventoryItem`,
//! `Struct_ItemEditableInfo`, `Struct_BaseItemInfo`), adding:
//! - `(cols, rows)` cell occupancy matrix (`Option<u64>` instance IDs) for multi-cell footprints.
//! - 90° item rotation (`rotated: bool`) with deterministic `(y, x)` row-major `auto_place`
//!   (upright scan first, then rotated scan).
//! - Stack splitting (`split_stack`), stack merging (`merge_stacks`), and item durability
//!   degradation / repair (`degrade_durability`, `repair_item`).
//! - 10-slot quickbar hotkey bindings (`[Option<u64>; 10]`) with automatic cleanup on removal.
//! - Atomic container transfers (`transfer_to_container`, `transfer_all_to_container`) with
//!   full rollback when the destination grid cannot fit the transferred item(s).
//!
//! Licensed under `MPL-2.0` as part of the Foreplay runtime substrate.

use std::collections::BTreeMap;

use bevy_ecs::prelude::Component;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Number of quickbar hotkey slots exposed on [`SpatialGridInventory`].
pub const QUICKBAR_SLOTS: usize = 10;

/// Errors returned by [`SpatialGridInventory`] operations.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SpatialGridError {
    #[error("invalid dimensions ({width}x{height}): width and height must be >= 1")]
    InvalidDimensions { width: u16, height: u16 },
    #[error(
        "placement ({x}, {y}) with footprint {width}x{height} exceeds {cols}x{rows} grid bounds"
    )]
    OutOfBounds {
        x: u16,
        y: u16,
        width: u16,
        height: u16,
        cols: u16,
        rows: u16,
    },
    #[error("grid cell ({x}, {y}) is already occupied by instance {occupant_id}")]
    CellOccupied { x: u16, y: u16, occupant_id: u64 },
    #[error("no space in spatial grid for `{item_id}` ({width}x{height})")]
    GridFull {
        item_id: String,
        width: u16,
        height: u16,
    },
    #[error("item instance {0} not found in spatial grid")]
    ItemNotFound(u64),
    #[error("item `{item_id}` does not allow 90-degree rotation")]
    RotationNotAllowed { item_id: String },
    #[error("invalid quantity {quantity} for `{item_id}` (max_stack: {max_stack})")]
    InvalidQuantity {
        item_id: String,
        quantity: u32,
        max_stack: u32,
    },
    #[error("cannot split {requested} from instance {instance_id} with current quantity {current}")]
    InvalidSplitCount {
        instance_id: u64,
        requested: u32,
        current: u32,
    },
    #[error("cannot merge instance {src_id} into {dst_id}: {reason}")]
    IncompatibleMerge {
        src_id: u64,
        dst_id: u64,
        reason: &'static str,
    },
    #[error("destination stack {dst_id} is already at max_stack ({max_stack})")]
    MergeStackFull { dst_id: u64, max_stack: u32 },
    #[error("item instance {0} does not track durability")]
    ItemNoDurability(u64),
    #[error("quickbar slot {slot} out of range (0..{max_slots})")]
    InvalidQuickbarSlot { slot: usize, max_slots: usize },
    #[error("cannot transfer items from a spatial grid into itself")]
    CannotSelfTransfer,
}

/// Static spatial item blueprint (footprint, stack cap, durability cap, rotation flag).
///
/// Mirrors `AdventurerSInventoryKit` `Struct_BaseItemInfo` / `Struct_ItemMasterInfo`
/// extended with 2D grid dimensions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialItemSpec {
    pub item_id: String,
    pub width: u16,
    pub height: u16,
    pub max_stack: u32,
    pub max_durability: Option<u32>,
    pub rotatable: bool,
    pub unit_weight_grams: u32,
}

impl SpatialItemSpec {
    /// Creates a non-stackable, rotatable item spec with unit dimensions `(width, height)`.
    #[must_use]
    pub fn new(item_id: impl Into<String>, width: u16, height: u16) -> Self {
        Self {
            item_id: item_id.into(),
            width,
            height,
            max_stack: 1,
            max_durability: None,
            rotatable: true,
            unit_weight_grams: 0,
        }
    }

    /// Sets the maximum stack size (clamped to `>= 1`).
    #[must_use]
    pub fn with_max_stack(mut self, max_stack: u32) -> Self {
        self.max_stack = max_stack.max(1);
        self
    }

    /// Enables durability tracking starting at `max_durability`.
    #[must_use]
    pub fn with_max_durability(mut self, max_durability: u32) -> Self {
        self.max_durability = Some(max_durability.max(1));
        self
    }

    /// Configures whether 90-degree rotation is permitted.
    #[must_use]
    pub fn with_rotatable(mut self, rotatable: bool) -> Self {
        self.rotatable = rotatable;
        self
    }

    /// Sets per-unit weight in grams.
    #[must_use]
    pub fn with_weight_grams(mut self, unit_weight_grams: u32) -> Self {
        self.unit_weight_grams = unit_weight_grams;
        self
    }
}

/// Resolved grid origin and orientation for an item footprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GridPlacement {
    pub x: u16,
    pub y: u16,
    pub rotated: bool,
}

/// Placed item stack instance inside [`SpatialGridInventory`].
///
/// Mirrors `Struct_InventoryItem` + `Struct_ItemEditableInfo` (`Amount`, item state)
/// with 2D grid anchor `(x, y)`, `rotated` orientation, and durability tracking.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialItemInstance {
    pub instance_id: u64,
    pub item_id: String,
    pub x: u16,
    pub y: u16,
    pub base_width: u16,
    pub base_height: u16,
    pub rotated: bool,
    pub quantity: u32,
    pub max_stack: u32,
    pub durability: Option<u32>,
    pub max_durability: Option<u32>,
    pub broken: bool,
    pub rotatable: bool,
    pub unit_weight_grams: u32,
}

impl SpatialItemInstance {
    /// Effective `(width, height)` in cells after applying 90-degree rotation.
    #[must_use]
    pub const fn effective_dimensions(&self) -> (u16, u16) {
        if self.rotated {
            (self.base_height, self.base_width)
        } else {
            (self.base_width, self.base_height)
        }
    }

    /// Returns the `(x, y, rotated)` placement of this item.
    #[must_use]
    pub const fn placement(&self) -> GridPlacement {
        GridPlacement {
            x: self.x,
            y: self.y,
            rotated: self.rotated,
        }
    }

    /// Returns `true` when durability has reached `0`.
    #[must_use]
    pub const fn is_broken(&self) -> bool {
        self.broken
    }

    /// Total weight in grams (`unit_weight_grams * quantity`).
    #[must_use]
    pub fn total_weight_grams(&self) -> u64 {
        u64::from(self.unit_weight_grams) * u64::from(self.quantity)
    }
}

/// Deterministic 2D Tetris spatial grid inventory with rotation, stacking,
/// durability, quickbar hotkeys, and atomic container transfers.
///
/// Mirrors `AdventurerSInventoryKit`'s `BP_InventoryComponent` & `Widget_ItemGridPanel`
/// (`CalculateEmptySpaces`, `AddItem`, row-major `(y, x)` grid occupancy).
#[derive(Component, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpatialGridInventory {
    pub cols: u16,
    pub rows: u16,
    cells: Vec<Option<u64>>,
    items: BTreeMap<u64, SpatialItemInstance>,
    pub quickbar: [Option<u64>; QUICKBAR_SLOTS],
    next_instance_id: u64,
}

impl Default for SpatialGridInventory {
    fn default() -> Self {
        Self::new(10, 6)
    }
}

impl SpatialGridInventory {
    /// Creates a `(cols, rows)` spatial grid inventory.
    ///
    /// # Panics
    /// Panics if `cols == 0` or `rows == 0`. Use [`Self::try_new`] for fallible construction.
    #[must_use]
    pub fn new(cols: u16, rows: u16) -> Self {
        Self::try_new(cols, rows).expect("SpatialGridInventory dimensions must be >= 1")
    }

    /// Creates a `(cols, rows)` spatial grid inventory, returning an error if either dimension is `0`.
    pub fn try_new(cols: u16, rows: u16) -> Result<Self, SpatialGridError> {
        if cols == 0 || rows == 0 {
            return Err(SpatialGridError::InvalidDimensions {
                width: cols,
                height: rows,
            });
        }
        let total = usize::from(cols) * usize::from(rows);
        Ok(Self {
            cols,
            rows,
            cells: vec![None; total],
            items: BTreeMap::new(),
            quickbar: [None; QUICKBAR_SLOTS],
            next_instance_id: 1,
        })
    }

    /// Returns the occupying `instance_id` at `(x, y)`, or `None` if empty or out of bounds.
    #[must_use]
    pub fn cell(&self, x: u16, y: u16) -> Option<u64> {
        if x >= self.cols || y >= self.rows {
            return None;
        }
        self.cells[self.cell_index(x, y)]
    }

    /// Returns a slice of the raw row-major occupancy grid (`len == cols * rows`).
    #[must_use]
    pub fn cells(&self) -> &[Option<u64>] {
        &self.cells
    }

    /// Returns an immutable reference to item `instance_id`.
    #[must_use]
    pub fn item(&self, instance_id: u64) -> Option<&SpatialItemInstance> {
        self.items.get(&instance_id)
    }

    /// Returns the item occupying cell `(x, y)`, if any.
    #[must_use]
    pub fn item_at(&self, x: u16, y: u16) -> Option<&SpatialItemInstance> {
        self.cell(x, y).and_then(|id| self.items.get(&id))
    }

    /// Iterates over all placed items in deterministic ascending `instance_id` order.
    pub fn items(&self) -> impl Iterator<Item = &SpatialItemInstance> {
        self.items.values()
    }

    /// Number of distinct item instances currently in the grid.
    #[must_use]
    pub fn item_count(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if no items are stored in the grid.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Number of occupied cells in the grid.
    #[must_use]
    pub fn occupied_cell_count(&self) -> usize {
        self.cells.iter().filter(|c| c.is_some()).count()
    }

    /// Number of free cells in the grid.
    #[must_use]
    pub fn free_cell_count(&self) -> usize {
        self.cells.len() - self.occupied_cell_count()
    }

    /// Total stack quantity of `item_id` across all placed instances.
    #[must_use]
    pub fn total_quantity_of(&self, item_id: &str) -> u32 {
        self.items
            .values()
            .filter(|item| item.item_id == item_id)
            .map(|item| item.quantity)
            .sum()
    }

    /// Total carried weight in grams across all placed items.
    #[must_use]
    pub fn total_weight_grams(&self) -> u64 {
        self.items
            .values()
            .map(SpatialItemInstance::total_weight_grams)
            .sum()
    }

    /// Checks whether a footprint of `(width, height)` fits at `(x, y)`.
    ///
    /// If `ignore_instance` is `Some(id)`, cells currently owned by `id` are treated as free
    /// (used for in-place move and rotation checks).
    pub fn can_place_footprint(
        &self,
        x: u16,
        y: u16,
        width: u16,
        height: u16,
        ignore_instance: Option<u64>,
    ) -> Result<(), SpatialGridError> {
        if width == 0 || height == 0 {
            return Err(SpatialGridError::InvalidDimensions { width, height });
        }
        let end_x = u32::from(x) + u32::from(width);
        let end_y = u32::from(y) + u32::from(height);
        if end_x > u32::from(self.cols) || end_y > u32::from(self.rows) {
            return Err(SpatialGridError::OutOfBounds {
                x,
                y,
                width,
                height,
                cols: self.cols,
                rows: self.rows,
            });
        }
        for dy in 0..height {
            let cy = y + dy;
            for dx in 0..width {
                let cx = x + dx;
                if let Some(occupant_id) = self.cells[self.cell_index(cx, cy)]
                    && Some(occupant_id) != ignore_instance
                {
                    return Err(SpatialGridError::CellOccupied {
                        x: cx,
                        y: cy,
                        occupant_id,
                    });
                }
            }
        }
        Ok(())
    }

    /// Places an item explicitly at `(x, y)` with `rotated` orientation.
    pub fn place_at(
        &mut self,
        spec: &SpatialItemSpec,
        quantity: u32,
        x: u16,
        y: u16,
        rotated: bool,
    ) -> Result<u64, SpatialGridError> {
        if spec.width == 0 || spec.height == 0 {
            return Err(SpatialGridError::InvalidDimensions {
                width: spec.width,
                height: spec.height,
            });
        }
        if !spec.rotatable && rotated {
            return Err(SpatialGridError::RotationNotAllowed {
                item_id: spec.item_id.clone(),
            });
        }
        let max_stack = spec.max_stack.max(1);
        if quantity == 0 || quantity > max_stack {
            return Err(SpatialGridError::InvalidQuantity {
                item_id: spec.item_id.clone(),
                quantity,
                max_stack,
            });
        }

        let (eff_w, eff_h) = effective_dims(spec.width, spec.height, rotated);
        self.can_place_footprint(x, y, eff_w, eff_h, None)?;

        let instance_id = self.allocate_instance_id();
        let instance = SpatialItemInstance {
            instance_id,
            item_id: spec.item_id.clone(),
            x,
            y,
            base_width: spec.width,
            base_height: spec.height,
            rotated,
            quantity,
            max_stack,
            durability: spec.max_durability,
            max_durability: spec.max_durability,
            broken: false,
            rotatable: spec.rotatable,
            unit_weight_grams: spec.unit_weight_grams,
        };
        self.write_footprint(x, y, eff_w, eff_h, Some(instance_id));
        self.items.insert(instance_id, instance);
        Ok(instance_id)
    }

    /// Finds the first deterministic `(y, x)` row-major placement for `(width, height)`.
    ///
    /// Scans upright `(width, height)` first; if no upright slot fits and `rotatable` is true
    /// (with `width != height`), scans rotated `(height, width)` in `(y, x)` row-major order.
    #[must_use]
    pub fn find_fit_position(
        &self,
        width: u16,
        height: u16,
        rotatable: bool,
    ) -> Option<GridPlacement> {
        if width == 0 || height == 0 {
            return None;
        }
        if let Some((x, y)) = self.scan_row_major(width, height) {
            return Some(GridPlacement {
                x,
                y,
                rotated: false,
            });
        }
        if rotatable
            && width != height
            && let Some((x, y)) = self.scan_row_major(height, width)
        {
            return Some(GridPlacement {
                x,
                y,
                rotated: true,
            });
        }
        None
    }

    /// Automatically places `spec` by scanning upright first, then 90°-rotated, in
    /// deterministic `(y, x)` row-major order.
    pub fn auto_place(
        &mut self,
        spec: &SpatialItemSpec,
        quantity: u32,
    ) -> Result<u64, SpatialGridError> {
        if spec.width == 0 || spec.height == 0 {
            return Err(SpatialGridError::InvalidDimensions {
                width: spec.width,
                height: spec.height,
            });
        }
        let placement = self
            .find_fit_position(spec.width, spec.height, spec.rotatable)
            .ok_or_else(|| SpatialGridError::GridFull {
                item_id: spec.item_id.clone(),
                width: spec.width,
                height: spec.height,
            })?;
        self.place_at(spec, quantity, placement.x, placement.y, placement.rotated)
    }

    /// Moves `instance_id` to `(new_x, new_y)` with `new_rotated` orientation.
    pub fn move_item(
        &mut self,
        instance_id: u64,
        new_x: u16,
        new_y: u16,
        new_rotated: bool,
    ) -> Result<(), SpatialGridError> {
        let existing = self
            .items
            .get(&instance_id)
            .ok_or(SpatialGridError::ItemNotFound(instance_id))?
            .clone();

        if !existing.rotatable && new_rotated {
            return Err(SpatialGridError::RotationNotAllowed {
                item_id: existing.item_id,
            });
        }

        let (old_w, old_h) = existing.effective_dimensions();
        let (new_w, new_h) = effective_dims(existing.base_width, existing.base_height, new_rotated);
        self.can_place_footprint(new_x, new_y, new_w, new_h, Some(instance_id))?;

        self.write_footprint(existing.x, existing.y, old_w, old_h, None);
        self.write_footprint(new_x, new_y, new_w, new_h, Some(instance_id));

        if let Some(item) = self.items.get_mut(&instance_id) {
            item.x = new_x;
            item.y = new_y;
            item.rotated = new_rotated;
        }
        Ok(())
    }

    /// Toggles 90-degree rotation of `instance_id` in-place, returning the new `rotated` flag.
    pub fn rotate_item(&mut self, instance_id: u64) -> Result<bool, SpatialGridError> {
        let existing = self
            .items
            .get(&instance_id)
            .ok_or(SpatialGridError::ItemNotFound(instance_id))?;
        let next_rotated = !existing.rotated;
        let x = existing.x;
        let y = existing.y;
        self.move_item(instance_id, x, y, next_rotated)?;
        Ok(next_rotated)
    }

    /// Removes `instance_id` from the grid, clearing its cells and any quickbar bindings.
    pub fn remove_item(
        &mut self,
        instance_id: u64,
    ) -> Result<SpatialItemInstance, SpatialGridError> {
        let removed = self
            .items
            .remove(&instance_id)
            .ok_or(SpatialGridError::ItemNotFound(instance_id))?;
        let (w, h) = removed.effective_dimensions();
        self.write_footprint(removed.x, removed.y, w, h, None);
        self.clear_quickbar_references(instance_id);
        Ok(removed)
    }

    /// Splits `count` items off `instance_id` into a newly placed stack, returning the new ID.
    ///
    /// Atomic: if no space exists in the grid for the split stack, `instance_id` is unchanged.
    pub fn split_stack(&mut self, instance_id: u64, count: u32) -> Result<u64, SpatialGridError> {
        let source = self
            .items
            .get(&instance_id)
            .ok_or(SpatialGridError::ItemNotFound(instance_id))?
            .clone();

        if count == 0 || count >= source.quantity {
            return Err(SpatialGridError::InvalidSplitCount {
                instance_id,
                requested: count,
                current: source.quantity,
            });
        }

        let placement = self
            .find_fit_position(source.base_width, source.base_height, source.rotatable)
            .ok_or_else(|| SpatialGridError::GridFull {
                item_id: source.item_id.clone(),
                width: source.base_width,
                height: source.base_height,
            })?;

        let new_id = self.allocate_instance_id();
        let (eff_w, eff_h) =
            effective_dims(source.base_width, source.base_height, placement.rotated);

        let split_instance = SpatialItemInstance {
            instance_id: new_id,
            item_id: source.item_id,
            x: placement.x,
            y: placement.y,
            base_width: source.base_width,
            base_height: source.base_height,
            rotated: placement.rotated,
            quantity: count,
            max_stack: source.max_stack,
            durability: source.durability,
            max_durability: source.max_durability,
            broken: source.broken,
            rotatable: source.rotatable,
            unit_weight_grams: source.unit_weight_grams,
        };

        if let Some(src_mut) = self.items.get_mut(&instance_id) {
            src_mut.quantity -= count;
        }
        self.write_footprint(placement.x, placement.y, eff_w, eff_h, Some(new_id));
        self.items.insert(new_id, split_instance);
        Ok(new_id)
    }

    /// Merges as much of `src_id` into `dst_id` as `dst.max_stack` allows.
    ///
    /// Returns the number of items transferred from `src_id` to `dst_id`. When `src_id` reaches
    /// `0` quantity, it is cleanly removed from the grid and quickbar.
    pub fn merge_stacks(&mut self, src_id: u64, dst_id: u64) -> Result<u32, SpatialGridError> {
        if src_id == dst_id {
            return Err(SpatialGridError::IncompatibleMerge {
                src_id,
                dst_id,
                reason: "cannot merge stack into itself",
            });
        }
        let src = self
            .items
            .get(&src_id)
            .ok_or(SpatialGridError::ItemNotFound(src_id))?
            .clone();
        let dst = self
            .items
            .get(&dst_id)
            .ok_or(SpatialGridError::ItemNotFound(dst_id))?
            .clone();

        if src.item_id != dst.item_id {
            return Err(SpatialGridError::IncompatibleMerge {
                src_id,
                dst_id,
                reason: "item_id mismatch",
            });
        }
        if src.durability != dst.durability
            || src.max_durability != dst.max_durability
            || src.broken != dst.broken
        {
            return Err(SpatialGridError::IncompatibleMerge {
                src_id,
                dst_id,
                reason: "durability state mismatch",
            });
        }
        if dst.quantity >= dst.max_stack {
            return Err(SpatialGridError::MergeStackFull {
                dst_id,
                max_stack: dst.max_stack,
            });
        }

        let room = dst.max_stack - dst.quantity;
        let moved = room.min(src.quantity);

        if let Some(dst_mut) = self.items.get_mut(&dst_id) {
            dst_mut.quantity += moved;
        }
        let remaining = src.quantity - moved;
        if remaining == 0 {
            self.remove_item(src_id)?;
        } else if let Some(src_mut) = self.items.get_mut(&src_id) {
            src_mut.quantity = remaining;
        }
        Ok(moved)
    }

    /// Reduces durability of `instance_id` by `amount`, marking it `broken` when it hits `0`.
    ///
    /// Returns `(new_durability, is_broken)`.
    pub fn degrade_durability(
        &mut self,
        instance_id: u64,
        amount: u32,
    ) -> Result<(u32, bool), SpatialGridError> {
        let item = self
            .items
            .get_mut(&instance_id)
            .ok_or(SpatialGridError::ItemNotFound(instance_id))?;
        let current = item
            .durability
            .ok_or(SpatialGridError::ItemNoDurability(instance_id))?;
        let next = current.saturating_sub(amount);
        item.durability = Some(next);
        item.broken = next == 0;
        Ok((next, item.broken))
    }

    /// Repairs durability of `instance_id` by up to `amount`, capped at `max_durability`.
    ///
    /// Clears the `broken` flag if durability rises above `0`. Returns the new durability.
    pub fn repair_item(&mut self, instance_id: u64, amount: u32) -> Result<u32, SpatialGridError> {
        let item = self
            .items
            .get_mut(&instance_id)
            .ok_or(SpatialGridError::ItemNotFound(instance_id))?;
        let (Some(current), Some(max)) = (item.durability, item.max_durability) else {
            return Err(SpatialGridError::ItemNoDurability(instance_id));
        };
        let next = current.saturating_add(amount).min(max);
        item.durability = Some(next);
        item.broken = next == 0;
        Ok(next)
    }

    /// Fully restores durability of `instance_id` to `max_durability`.
    pub fn repair_item_full(&mut self, instance_id: u64) -> Result<u32, SpatialGridError> {
        let max = self
            .items
            .get(&instance_id)
            .ok_or(SpatialGridError::ItemNotFound(instance_id))?
            .max_durability
            .ok_or(SpatialGridError::ItemNoDurability(instance_id))?;
        self.repair_item(instance_id, max)
    }

    /// Binds `instance_id` to quickbar hotkey `slot` (`0..10`), clearing any prior slot
    /// bound to the same `instance_id`.
    pub fn assign_quickbar(
        &mut self,
        slot: usize,
        instance_id: u64,
    ) -> Result<(), SpatialGridError> {
        if slot >= QUICKBAR_SLOTS {
            return Err(SpatialGridError::InvalidQuickbarSlot {
                slot,
                max_slots: QUICKBAR_SLOTS,
            });
        }
        if !self.items.contains_key(&instance_id) {
            return Err(SpatialGridError::ItemNotFound(instance_id));
        }
        self.clear_quickbar_references(instance_id);
        self.quickbar[slot] = Some(instance_id);
        Ok(())
    }

    /// Clears quickbar hotkey `slot` (`0..10`), returning the previously bound `instance_id`.
    pub fn clear_quickbar_slot(&mut self, slot: usize) -> Result<Option<u64>, SpatialGridError> {
        if slot >= QUICKBAR_SLOTS {
            return Err(SpatialGridError::InvalidQuickbarSlot {
                slot,
                max_slots: QUICKBAR_SLOTS,
            });
        }
        Ok(self.quickbar[slot].take())
    }

    /// Looks up the item bound to quickbar hotkey `slot` (`0..10`).
    pub fn get_quickbar_item(
        &self,
        slot: usize,
    ) -> Result<Option<&SpatialItemInstance>, SpatialGridError> {
        if slot >= QUICKBAR_SLOTS {
            return Err(SpatialGridError::InvalidQuickbarSlot {
                slot,
                max_slots: QUICKBAR_SLOTS,
            });
        }
        Ok(self.quickbar[slot].and_then(|id| self.items.get(&id)))
    }

    /// Finds the quickbar slot currently bound to `instance_id`, if any.
    #[must_use]
    pub fn quickbar_slot_of(&self, instance_id: u64) -> Option<usize> {
        self.quickbar
            .iter()
            .position(|bound| *bound == Some(instance_id))
    }

    /// Atomically transfers `instance_id` from `self` (e.g., a loot chest) into `dst` (e.g.,
    /// player backpack), returning the newly assigned `instance_id` inside `dst`.
    ///
    /// If `dst` cannot fit the item (even rotated), returns [`SpatialGridError::GridFull`] and
    /// leaves BOTH `self` and `dst` completely unmodified (no duplication, no loss).
    pub fn transfer_to_container(
        &mut self,
        dst: &mut SpatialGridInventory,
        instance_id: u64,
    ) -> Result<u64, SpatialGridError> {
        if std::ptr::eq(self, dst) {
            return Err(SpatialGridError::CannotSelfTransfer);
        }
        let item = self
            .items
            .get(&instance_id)
            .ok_or(SpatialGridError::ItemNotFound(instance_id))?
            .clone();

        let new_id = dst.auto_place_existing(&item)?;
        self.remove_item(instance_id)?;
        Ok(new_id)
    }

    /// Atomically transfers ALL items from `self` into `dst` in deterministic `instance_id`
    /// order.
    ///
    /// If any item fails to fit in `dst`, the entire transfer rolls back so neither `self` nor
    /// `dst` is mutated.
    pub fn transfer_all_to_container(
        &mut self,
        dst: &mut SpatialGridInventory,
    ) -> Result<Vec<u64>, SpatialGridError> {
        if std::ptr::eq(self, dst) {
            return Err(SpatialGridError::CannotSelfTransfer);
        }
        let mut dst_sim = dst.clone();
        let mut new_ids = Vec::with_capacity(self.items.len());
        for item in self.items.values() {
            let new_id = dst_sim.auto_place_existing(item)?;
            new_ids.push(new_id);
        }

        *dst = dst_sim;
        self.clear();
        Ok(new_ids)
    }

    /// Clears all items, occupancy cells, and quickbar bindings (retaining grid dimensions).
    pub fn clear(&mut self) {
        self.cells.fill(None);
        self.items.clear();
        self.quickbar = [None; QUICKBAR_SLOTS];
    }

    /// Validates internal grid/item/quickbar consistency invariants.
    pub fn validate_invariants(&self) -> Result<(), String> {
        let expected_cells = usize::from(self.cols) * usize::from(self.rows);
        if self.cells.len() != expected_cells {
            return Err(format!(
                "cell buffer len {} != {}x{}",
                self.cells.len(),
                self.cols,
                self.rows
            ));
        }

        let mut expected_occupied = 0usize;
        for (id, item) in &self.items {
            if item.instance_id != *id {
                return Err(format!(
                    "key {id} mismatches item.instance_id {}",
                    item.instance_id
                ));
            }
            if item.quantity == 0 || item.quantity > item.max_stack {
                return Err(format!(
                    "item {id} has invalid quantity {} (max {})",
                    item.quantity, item.max_stack
                ));
            }
            if let (Some(dur), Some(max_dur)) = (item.durability, item.max_durability) {
                if dur > max_dur {
                    return Err(format!("item {id} durability {dur} > max {max_dur}"));
                }
                if item.broken != (dur == 0) {
                    return Err(format!("item {id} broken flag inconsistent with dur={dur}"));
                }
            } else if item.durability.is_some() || item.max_durability.is_some() || item.broken {
                return Err(format!("item {id} has partial durability metadata"));
            }

            let (w, h) = item.effective_dimensions();
            if w == 0 || h == 0 {
                return Err(format!("item {id} has zero dimension {w}x{h}"));
            }
            if u32::from(item.x) + u32::from(w) > u32::from(self.cols)
                || u32::from(item.y) + u32::from(h) > u32::from(self.rows)
            {
                return Err(format!("item {id} out of bounds"));
            }
            for dy in 0..h {
                for dx in 0..w {
                    let cx = item.x + dx;
                    let cy = item.y + dy;
                    if self.cell(cx, cy) != Some(*id) {
                        return Err(format!(
                            "cell ({cx}, {cy}) expected Some({id}), got {:?}",
                            self.cell(cx, cy)
                        ));
                    }
                    expected_occupied += 1;
                }
            }
        }

        if self.occupied_cell_count() != expected_occupied {
            return Err(format!(
                "occupied cells {} != sum of footprints {}",
                self.occupied_cell_count(),
                expected_occupied
            ));
        }

        for (slot, bound) in self.quickbar.iter().enumerate() {
            if let Some(id) = bound
                && !self.items.contains_key(id)
            {
                return Err(format!("quickbar slot {slot} points to missing item {id}"));
            }
        }

        Ok(())
    }

    fn auto_place_existing(
        &mut self,
        template: &SpatialItemInstance,
    ) -> Result<u64, SpatialGridError> {
        let placement = self
            .find_fit_position(
                template.base_width,
                template.base_height,
                template.rotatable,
            )
            .ok_or_else(|| SpatialGridError::GridFull {
                item_id: template.item_id.clone(),
                width: template.base_width,
                height: template.base_height,
            })?;

        let new_id = self.allocate_instance_id();
        let (eff_w, eff_h) =
            effective_dims(template.base_width, template.base_height, placement.rotated);
        let placed = SpatialItemInstance {
            instance_id: new_id,
            item_id: template.item_id.clone(),
            x: placement.x,
            y: placement.y,
            base_width: template.base_width,
            base_height: template.base_height,
            rotated: placement.rotated,
            quantity: template.quantity,
            max_stack: template.max_stack,
            durability: template.durability,
            max_durability: template.max_durability,
            broken: template.broken,
            rotatable: template.rotatable,
            unit_weight_grams: template.unit_weight_grams,
        };
        self.write_footprint(placement.x, placement.y, eff_w, eff_h, Some(new_id));
        self.items.insert(new_id, placed);
        Ok(new_id)
    }

    fn scan_row_major(&self, width: u16, height: u16) -> Option<(u16, u16)> {
        if width > self.cols || height > self.rows {
            return None;
        }
        let max_x = self.cols - width;
        let max_y = self.rows - height;
        for y in 0..=max_y {
            for x in 0..=max_x {
                if self.can_place_footprint(x, y, width, height, None).is_ok() {
                    return Some((x, y));
                }
            }
        }
        None
    }

    fn allocate_instance_id(&mut self) -> u64 {
        let id = self.next_instance_id;
        self.next_instance_id += 1;
        id
    }

    fn cell_index(&self, x: u16, y: u16) -> usize {
        usize::from(y) * usize::from(self.cols) + usize::from(x)
    }

    fn write_footprint(&mut self, x: u16, y: u16, width: u16, height: u16, value: Option<u64>) {
        for dy in 0..height {
            let cy = y + dy;
            for dx in 0..width {
                let cx = x + dx;
                let idx = self.cell_index(cx, cy);
                self.cells[idx] = value;
            }
        }
    }

    fn clear_quickbar_references(&mut self, instance_id: u64) {
        for slot in &mut self.quickbar {
            if *slot == Some(instance_id) {
                *slot = None;
            }
        }
    }
}

const fn effective_dims(base_width: u16, base_height: u16, rotated: bool) -> (u16, u16) {
    if rotated {
        (base_height, base_width)
    } else {
        (base_width, base_height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rifle_spec() -> SpatialItemSpec {
        SpatialItemSpec::new("rifle_mk2", 2, 4)
            .with_max_durability(100)
            .with_weight_grams(4200)
    }

    fn shield_spec() -> SpatialItemSpec {
        SpatialItemSpec::new("spartan_shield", 2, 2)
            .with_max_durability(150)
            .with_weight_grams(3500)
    }

    fn potion_spec() -> SpatialItemSpec {
        SpatialItemSpec::new("crimson_vial", 1, 1)
            .with_max_stack(10)
            .with_weight_grams(250)
    }

    #[test]
    fn placement_bounds_and_collision_rejection() {
        let mut grid = SpatialGridInventory::new(6, 5);
        let rifle = rifle_spec(); // 2x4
        let shield = shield_spec(); // 2x2

        // Place rifle upright at (0, 0) -> covers x in [0,2), y in [0,4).
        let rifle_id = grid.place_at(&rifle, 1, 0, 0, false).unwrap();
        assert_eq!(grid.occupied_cell_count(), 8);
        assert_eq!(grid.cell(1, 3), Some(rifle_id));
        assert_eq!(grid.cell(2, 0), None);

        // Collision at (1, 2) for 2x2 shield must fail without mutating grid.
        let err = grid.place_at(&shield, 1, 1, 2, false).unwrap_err();
        assert_eq!(
            err,
            SpatialGridError::CellOccupied {
                x: 1,
                y: 2,
                occupant_id: rifle_id,
            }
        );

        // Out of bounds at (5, 0) for 2x2 shield must fail.
        let oob = grid.place_at(&shield, 1, 5, 0, false).unwrap_err();
        assert!(matches!(oob, SpatialGridError::OutOfBounds { .. }));

        // Valid adjacent placement at (2, 0) succeeds.
        let shield_id = grid.place_at(&shield, 1, 2, 0, false).unwrap();
        assert_eq!(grid.item(shield_id).unwrap().effective_dimensions(), (2, 2));
        assert_eq!(grid.occupied_cell_count(), 12);
        grid.validate_invariants().unwrap();
    }

    #[test]
    fn rotation_auto_fits_into_narrow_horizontal_gap() {
        // 5x4 grid: block top 2 rows completely except leave a 4x2 horizontal strip at y=2..4!
        let mut grid = SpatialGridInventory::new(5, 4);
        let blocker = SpatialItemSpec::new("iron_ingot", 1, 1);
        // Fill rows y=0, y=1 completely (columns 0..5).
        for y in 0..2 {
            for x in 0..5 {
                grid.place_at(&blocker, 1, x, y, false).unwrap();
            }
        }
        // Fill column x=0 for y=2..4, leaving a 4x2 gap at x=1..5, y=2..4.
        grid.place_at(&blocker, 1, 0, 2, false).unwrap();
        grid.place_at(&blocker, 1, 0, 3, false).unwrap();

        // A 2x4 rifle cannot fit upright (height 4 > remaining height 2),
        // so auto_place must rotate it 90° to 4x2 and place it at (1, 2)!
        let rifle = rifle_spec();
        let rifle_id = grid.auto_place(&rifle, 1).unwrap();
        let placed = grid.item(rifle_id).unwrap();
        assert_eq!(placed.x, 1);
        assert_eq!(placed.y, 2);
        assert!(placed.rotated);
        assert_eq!(placed.effective_dimensions(), (4, 2));
        assert_eq!(grid.free_cell_count(), 0);

        // Next item fails cleanly with GridFull.
        let err = grid.auto_place(&potion_spec(), 1).unwrap_err();
        assert!(matches!(err, SpatialGridError::GridFull { .. }));
        grid.validate_invariants().unwrap();
    }

    #[test]
    fn auto_place_prefers_upright_row_major_before_rotated() {
        let mut grid = SpatialGridInventory::new(5, 4);
        let blocker = SpatialItemSpec::new("pebble", 1, 1);
        // Block (0, 0) so upright 2x4 cannot go at (0, 0); it must pick (1, 0) upright
        // rather than rotating to 4x2 at (1, 0) or elsewhere.
        grid.place_at(&blocker, 1, 0, 0, false).unwrap();

        let rifle_id = grid.auto_place(&rifle_spec(), 1).unwrap();
        let placed = grid.item(rifle_id).unwrap();
        assert_eq!(placed.x, 1);
        assert_eq!(placed.y, 0);
        assert!(!placed.rotated);
        grid.validate_invariants().unwrap();
    }

    #[test]
    fn move_and_in_place_rotation_respect_collisions() {
        let mut grid = SpatialGridInventory::new(6, 5);
        let spear = SpatialItemSpec::new("spear", 1, 3); // 1x3 upright, 3x1 rotated
        let id = grid.place_at(&spear, 1, 0, 0, false).unwrap();

        // Rotating in-place at (0, 0) -> 3x1 succeeds.
        assert!(grid.rotate_item(id).unwrap());
        assert_eq!(grid.item(id).unwrap().effective_dimensions(), (3, 1));
        assert_eq!(grid.cell(0, 1), None);
        assert_eq!(grid.cell(2, 0), Some(id));

        // Put a blocker at (0, 1); rotating back to upright 1x3 collides at (0, 1).
        grid.place_at(&potion_spec(), 1, 0, 1, false).unwrap();
        let err = grid.rotate_item(id).unwrap_err();
        assert!(matches!(
            err,
            SpatialGridError::CellOccupied { x: 0, y: 1, .. }
        ));
        assert!(grid.item(id).unwrap().rotated);

        // Move spear to (3, 1) upright.
        grid.move_item(id, 3, 1, false).unwrap();
        assert_eq!(grid.cell(2, 0), None);
        assert_eq!(grid.cell(3, 3), Some(id));
        grid.validate_invariants().unwrap();
    }

    #[test]
    fn stack_split_and_merge_conserve_total_quantity() {
        let mut grid = SpatialGridInventory::new(4, 2);
        let potion = potion_spec(); // max_stack = 10

        let stack_a = grid.auto_place(&potion, 8).unwrap();
        let stack_b = grid.split_stack(stack_a, 3).unwrap();
        assert_eq!(grid.item(stack_a).unwrap().quantity, 5);
        assert_eq!(grid.item(stack_b).unwrap().quantity, 3);
        assert_eq!(grid.total_quantity_of("crimson_vial"), 8);

        // Add another stack of 7 to test partial merge overflow (7 + 5 -> 10 + 2).
        let stack_c = grid.auto_place(&potion, 7).unwrap();
        assert_eq!(grid.total_quantity_of("crimson_vial"), 15);

        let moved_partial = grid.merge_stacks(stack_a, stack_c).unwrap();
        assert_eq!(moved_partial, 3);
        assert_eq!(grid.item(stack_c).unwrap().quantity, 10);
        assert_eq!(grid.item(stack_a).unwrap().quantity, 2);
        assert_eq!(grid.total_quantity_of("crimson_vial"), 15);

        // Full merge of stack_a (2) into stack_b (3) -> stack_b has 5, stack_a is removed.
        let moved_full = grid.merge_stacks(stack_a, stack_b).unwrap();
        assert_eq!(moved_full, 2);
        assert_eq!(grid.item(stack_b).unwrap().quantity, 5);
        assert!(grid.item(stack_a).is_none());
        assert_eq!(grid.total_quantity_of("crimson_vial"), 15);

        // Invalid split count (0 or >= quantity) leaves stack unchanged.
        assert!(matches!(
            grid.split_stack(stack_b, 5),
            Err(SpatialGridError::InvalidSplitCount { .. })
        ));
        assert_eq!(grid.item(stack_b).unwrap().quantity, 5);
        grid.validate_invariants().unwrap();
    }

    #[test]
    fn durability_degrade_break_and_repair_lifecycle() {
        let mut grid = SpatialGridInventory::new(4, 4);
        let shield_id = grid.auto_place(&shield_spec(), 1).unwrap();
        let potion_id = grid.auto_place(&potion_spec(), 2).unwrap();

        // Non-durability item rejects degrade/repair.
        assert_eq!(
            grid.degrade_durability(potion_id, 1),
            Err(SpatialGridError::ItemNoDurability(potion_id))
        );

        let (dur, broken) = grid.degrade_durability(shield_id, 60).unwrap();
        assert_eq!(dur, 90);
        assert!(!broken);

        // Over-degrading clamps to 0 and sets broken=true.
        let (dur, broken) = grid.degrade_durability(shield_id, 200).unwrap();
        assert_eq!(dur, 0);
        assert!(broken);
        assert!(grid.item(shield_id).unwrap().is_broken());

        // Partial repair clears broken flag.
        let repaired = grid.repair_item(shield_id, 40).unwrap();
        assert_eq!(repaired, 40);
        assert!(!grid.item(shield_id).unwrap().is_broken());

        // Over-repair clamps at max_durability (150).
        let full = grid.repair_item(shield_id, 999).unwrap();
        assert_eq!(full, 150);
        grid.validate_invariants().unwrap();
    }

    #[test]
    fn quickbar_hotkeys_and_removal_cleanup() {
        let mut grid = SpatialGridInventory::new(6, 4);
        let rifle_id = grid.auto_place(&rifle_spec(), 1).unwrap();
        let potion_id = grid.auto_place(&potion_spec(), 3).unwrap();

        grid.assign_quickbar(0, rifle_id).unwrap();
        grid.assign_quickbar(9, potion_id).unwrap();
        assert_eq!(
            grid.get_quickbar_item(0).unwrap().unwrap().item_id,
            "rifle_mk2"
        );
        assert_eq!(grid.quickbar_slot_of(potion_id), Some(9));

        // Reassigning rifle from slot 0 to slot 1 clears slot 0.
        grid.assign_quickbar(1, rifle_id).unwrap();
        assert_eq!(grid.quickbar[0], None);
        assert_eq!(grid.quickbar[1], Some(rifle_id));

        // Out-of-range slot fails cleanly.
        assert!(matches!(
            grid.assign_quickbar(10, rifle_id),
            Err(SpatialGridError::InvalidQuickbarSlot {
                slot: 10,
                max_slots: 10
            })
        ));

        // Removing the item automatically clears its quickbar binding.
        grid.remove_item(rifle_id).unwrap();
        assert_eq!(grid.quickbar[1], None);
        grid.validate_invariants().unwrap();
    }

    #[test]
    fn atomic_chest_to_player_transfer_and_full_grid_rollback() {
        let mut chest = SpatialGridInventory::new(6, 6);
        let mut player = SpatialGridInventory::new(3, 3); // 9 cells total

        let chest_shield = chest.auto_place(&shield_spec(), 1).unwrap(); // 2x2 = 4 cells
        let chest_rifle = chest.auto_place(&rifle_spec(), 1).unwrap(); // 2x4 = 8 cells
        chest.degrade_durability(chest_rifle, 35).unwrap(); // durability = 65/100

        // Single item transfer: shield (2x2) fits in player's 3x3 grid.
        let player_shield = chest
            .transfer_to_container(&mut player, chest_shield)
            .unwrap();
        assert!(chest.item(chest_shield).is_none());
        assert_eq!(
            player.item(player_shield).unwrap().item_id,
            "spartan_shield"
        );

        // Now player only has 5 free cells (3x3 minus 2x2), so 2x4 rifle (8 cells) cannot fit!
        // Attempting single-item transfer must fail atomically: rifle stays in chest, player unchanged.
        let chest_snapshot = chest.clone();
        let player_snapshot = player.clone();
        let err = chest
            .transfer_to_container(&mut player, chest_rifle)
            .unwrap_err();
        assert!(matches!(err, SpatialGridError::GridFull { .. }));
        assert_eq!(chest, chest_snapshot);
        assert_eq!(player, player_snapshot);

        // Test atomic multi-item loot-all rollback: chest has potion (1x1) + rifle (2x4).
        // Potion WOULD fit, rifle WOULD NOT -> transfer_all_to_container must roll back completely!
        let _chest_potion = chest.auto_place(&potion_spec(), 4).unwrap();
        let chest_before_loot_all = chest.clone();
        let player_before_loot_all = player.clone();
        let loot_all_err = chest.transfer_all_to_container(&mut player).unwrap_err();
        assert!(matches!(loot_all_err, SpatialGridError::GridFull { .. }));
        assert_eq!(chest, chest_before_loot_all);
        assert_eq!(player, player_before_loot_all);

        // Now expand to a larger player backpack (6x6) and transfer all items atomically.
        let mut large_bag = SpatialGridInventory::new(6, 6);
        let moved_ids = chest.transfer_all_to_container(&mut large_bag).unwrap();
        assert_eq!(moved_ids.len(), 2);
        assert!(chest.is_empty());
        assert_eq!(chest.occupied_cell_count(), 0);
        // Verify durability metadata survived transfer intact.
        let moved_rifle = large_bag
            .items()
            .find(|i| i.item_id == "rifle_mk2")
            .unwrap();
        assert_eq!(moved_rifle.durability, Some(65));
        assert_eq!(moved_rifle.max_durability, Some(100));

        chest.validate_invariants().unwrap();
        player.validate_invariants().unwrap();
        large_bag.validate_invariants().unwrap();
    }

    #[test]
    fn json_serde_roundtrip_preserves_grid_and_quickbar() {
        let mut grid = SpatialGridInventory::new(5, 4);
        let id1 = grid.auto_place(&rifle_spec(), 1).unwrap();
        let id2 = grid.auto_place(&potion_spec(), 4).unwrap();
        grid.degrade_durability(id1, 15).unwrap();
        grid.assign_quickbar(0, id1).unwrap();
        grid.assign_quickbar(2, id2).unwrap();

        let json = serde_json::to_string(&grid).unwrap();
        let restored: SpatialGridInventory = serde_json::from_str(&json).unwrap();
        assert_eq!(grid, restored);
        restored.validate_invariants().unwrap();
    }
}
