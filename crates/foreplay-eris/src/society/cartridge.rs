// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 5 — **Zero-Renderer Any-Game City Cartridge** (`extern "C"` ABI).
//!
//! Exposes `foreplay-eris::society` across a minimal opaque C-ABI handle so
//! Unity, Godot, Unreal, C/C++, Python, or WASM hosts can embed a living city
//! safely (`MAX_CARTRIDGE_EDGES` cap + `catch_unwind` firewall so Rust never
//! unwinds across `extern "C"`).
//!
//! All v1 and v2 symbols remain intact for backwards compatibility. v2 symbols
//! return explicit `ERIS_*` status codes (`i32`), support all incident kinds,
//! and expose readback accessors for edges, congestion, supply conservation,
//! active memes, and per-town 8-axis [`CultureField`] vectors. v3 symbols add
//! exact 5-lane [`DualCultureField`] readback and evaluation plus closed-loop
//! crowd ambient dB SPL and live `barge_in` breaking-alert counts. v3.1 adds
//! sub-hour [`eris_cartridge_step_seconds`] stepping and bounded
//! [`eris_time_crystal_forecast`] counterfactual forecasts (28 exports total).

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::SocietyState;
use super::culture_field::{CULTURE_AXES, CultureField, DUAL_CULTURE_LANES, DualCultureField};
use super::host::{HostIncident, RoadGraph, SimpleRoadGraph};
use super::media::PersonaTraits;
use super::time_crystal::{EventSchedule, TimeCrystalCity};
use super::timeline::{CounterfactualShock, TimeCrystalTimeline};
use super::traffic::SupplyLedger;

/// Hard allocation cap preventing `isize::MAX` overflow (`wasm32`) or OOM DoS.
pub const MAX_CARTRIDGE_EDGES: u32 = 1_000_000;
/// Hard allocation cap for [`eris_time_crystal_forecast`] preventing OOM DoS.
pub const MAX_FORECAST_QUARTERS: u32 = 100_000;
/// Number of `f32` trait-profile lanes consumed by [`eris_dual_culture_eval_5`].
pub const DUAL_PROFILE_LANES: usize = 5;

const HOUR_SECONDS_U32: u32 = 3_600;
const HOUR_SECONDS_F64: f64 = 3_600.0;
/// Upper bound (31 simulated days) on a single [`eris_cartridge_step_seconds`] call.
const MAX_STEP_SECONDS: f32 = 86_400.0 * 31.0;

/// Operation succeeded.
pub const ERIS_OK: i32 = 0;
/// Required pointer argument was null.
pub const ERIS_ERR_NULL: i32 = -1;
/// `edges == 0` or `edges > MAX_CARTRIDGE_EDGES`.
pub const ERIS_ERR_INVALID_EDGES: i32 = -2;
/// Edge index was outside `0..edge_count`.
pub const ERIS_ERR_OOB_EDGE: i32 = -3;
/// Town index was outside `0..towns`.
pub const ERIS_ERR_INVALID_TOWN: i32 = -4;
/// Caller-provided byte buffer was smaller than the required payload length.
pub const ERIS_ERR_BUFFER_TOO_SMALL: i32 = -5;
/// Requested meme ID or active meme index was not found.
pub const ERIS_ERR_NOT_FOUND: i32 = -6;
/// Floating-point input was non-finite (`NaN` or `±inf`).
pub const ERIS_ERR_INVALID_VALUE: i32 = -7;
/// A Rust panic was caught at the `extern "C"` firewall.
pub const ERIS_ERR_PANIC: i32 = -8;

/// Opaque handle owned by an external C/WASM/engine host.
#[derive(Debug)]
pub struct ErisCityCartridge {
    graph: SimpleRoadGraph,
    towns: u16,
    pub state: SocietyState,
    sub_hour_s: f64,
    applied_in_hour_s: u32,
}

impl ErisCityCartridge {
    fn finish_current_hour(&mut self) {
        let whole_to_end = HOUR_SECONDS_U32.saturating_sub(self.applied_in_hour_s);
        self.state.traffic.step_edges(
            &self.graph,
            self.state.hour,
            whole_to_end,
            &mut self.state.ledger,
        );
        self.state.media.decay_hour();
        self.state.hour = (self.state.hour + 1) % 24;
        if self.state.hour == 0 {
            self.state.day = self.state.day.wrapping_add(1);
        }
        self.sub_hour_s = 0.0;
        self.applied_in_hour_s = 0;
    }

    fn step_seconds(&mut self, dt_seconds: f32) {
        let mut remaining = f64::from(dt_seconds);
        while remaining > 0.0 {
            let to_hour_end = HOUR_SECONDS_F64 - self.sub_hour_s;
            if remaining >= to_hour_end {
                self.finish_current_hour();
                remaining -= to_hour_end;
            } else {
                self.sub_hour_s += remaining;
                if self.sub_hour_s >= HOUR_SECONDS_F64 {
                    self.finish_current_hour();
                } else {
                    let target_whole = self.sub_hour_s.floor() as u32;
                    let step_u32 = target_whole.saturating_sub(self.applied_in_hour_s);
                    if step_u32 > 0 {
                        self.state.traffic.step_edges(
                            &self.graph,
                            self.state.hour,
                            step_u32,
                            &mut self.state.ledger,
                        );
                        self.applied_in_hour_s = target_whole;
                    }
                }
                remaining = 0.0;
            }
        }
    }
}

/// Output summary written by [`eris_time_crystal_forecast`].
///
/// Layout is `#[repr(C)]` with natural 8-byte alignment and zero internal or
/// trailing padding (`72` bytes exact), matching `foreplay_eris_society.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErisForecastResult {
    /// Total population across all quarters at the end of the forecast horizon.
    pub final_population: u64,
    /// Zero-sum cash drift (saturated from `i128` to `i64`) across the baseline city.
    pub baseline_cash_drift_cents: i64,
    /// Zero-sum cash drift (saturated from `i128` to `i64`) across the forked city.
    pub fork_cash_drift_cents: i64,
    /// Change in household cash (`fork - baseline`, saturated from `i128` to `i64`).
    pub delta_households_cents: i64,
    /// Change in merchant cash (`fork - baseline`, saturated from `i128` to `i64`).
    pub delta_merchants_cents: i64,
    /// Change in total food stock (`fork - baseline`, saturated from `i128` to `i64`).
    pub delta_food_stock: i64,
    /// Change in cumulative shortages (`fork - baseline`).
    pub delta_shortages: i64,
    /// Deterministic FNV-1a 64-bit checksum of the final baseline timeline.
    pub timeline_checksum: u64,
    /// Simulated day reached by the forecast.
    pub final_day: u32,
    /// Number of quarters simulated (`1..=MAX_FORECAST_QUARTERS`).
    pub quarters: u32,
}

const _: () = {
    assert!(std::mem::size_of::<ErisForecastResult>() == 72);
    assert!(std::mem::offset_of!(ErisForecastResult, final_population) == 0);
    assert!(std::mem::offset_of!(ErisForecastResult, baseline_cash_drift_cents) == 8);
    assert!(std::mem::offset_of!(ErisForecastResult, fork_cash_drift_cents) == 16);
    assert!(std::mem::offset_of!(ErisForecastResult, delta_households_cents) == 24);
    assert!(std::mem::offset_of!(ErisForecastResult, delta_merchants_cents) == 32);
    assert!(std::mem::offset_of!(ErisForecastResult, delta_food_stock) == 40);
    assert!(std::mem::offset_of!(ErisForecastResult, delta_shortages) == 48);
    assert!(std::mem::offset_of!(ErisForecastResult, timeline_checksum) == 56);
    assert!(std::mem::offset_of!(ErisForecastResult, final_day) == 64);
    assert!(std::mem::offset_of!(ErisForecastResult, quarters) == 68);
};

#[inline]
fn guard_ffi_i32<F: FnOnce() -> i32>(f: F) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(ERIS_ERR_PANIC)
}

#[inline]
fn new_cartridge_box(
    edges: u32,
    towns: u16,
    treasury_cents: i64,
    merchants_cents: i64,
    households_cents: i64,
    depot_stock: u32,
) -> Box<ErisCityCartridge> {
    let towns = towns.max(1);
    let graph = SimpleRoadGraph::ring(edges as usize, towns);
    let ledger =
        SupplyLedger::new(treasury_cents, merchants_cents, households_cents, depot_stock);
    let state = SocietyState::new(&graph, ledger);
    Box::new(ErisCityCartridge {
        graph,
        towns,
        state,
        sub_hour_s: 0.0,
        applied_in_hour_s: 0,
    })
}

/// Shared incident validation and reporting helper for v2 C-ABI exports.
///
/// # Safety
/// - `ptr` must be null or a valid, exclusively synchronized pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_incident_id` must be null or writable for one `u32` and must not overlap `ptr`.
unsafe fn report_incident_v2(
    ptr: *mut ErisCityCartridge,
    incident: HostIncident,
    check_town: Option<u16>,
    out_incident_id: *mut u32,
) -> i32 {
    if !out_incident_id.is_null() {
        // SAFETY: Caller guarantees non-null `out_incident_id` is writable for `u32`.
        unsafe { std::ptr::write_unaligned(out_incident_id, 0) };
    }
    if ptr.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid and exclusively borrowed for this call.
        let c = unsafe { &mut *ptr };
        if let Some(town) = check_town
            && town >= c.towns
        {
            return ERIS_ERR_INVALID_TOWN;
        }
        let target_edge = match incident {
            HostIncident::Crash { edge, .. }
            | HostIncident::RoadBlock { edge, .. }
            | HostIncident::Fire { edge, .. }
            | HostIncident::SupplyShortage {
                depot_edge: edge, ..
            } => edge,
        };
        if (target_edge as usize) >= c.graph.edge_count() {
            return ERIS_ERR_OOB_EDGE;
        }
        let Some((id, _)) = c.state.report_incident(&c.graph, incident, None) else {
            return ERIS_ERR_OOB_EDGE;
        };
        if !out_incident_id.is_null() {
            // SAFETY: Caller guarantees non-null `out_incident_id` is writable for `u32`
            // and does not overlap `ptr`.
            unsafe { std::ptr::write_unaligned(out_incident_id, id) };
        }
        ERIS_OK
    })
}

// ---------------------------------------------------------------------------
// v1 C-ABI (preserved unchanged)
// ---------------------------------------------------------------------------

/// Allocates a new ring-city cartridge (`null` if `edges == 0 || edges > MAX_CARTRIDGE_EDGES`).
#[unsafe(no_mangle)]
pub extern "C" fn eris_cartridge_new(
    edges: u32,
    towns: u16,
    treasury_cents: i64,
    merchants_cents: i64,
    households_cents: i64,
    depot_stock: u32,
) -> *mut ErisCityCartridge {
    if edges == 0 || edges > MAX_CARTRIDGE_EDGES {
        return std::ptr::null_mut();
    }
    catch_unwind(|| {
        Box::into_raw(new_cartridge_box(
            edges,
            towns,
            treasury_cents,
            merchants_cents,
            households_cents,
            depot_stock,
        ))
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Frees a cartridge previously returned by [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
///
/// # Safety
/// `ptr` must be null or a unique, live, non-aliased pointer originally returned
/// by [`eris_cartridge_new`] or [`eris_cartridge_create_v2`] (matching allocator,
/// freed at most once, externally synchronized).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_free(ptr: *mut ErisCityCartridge) {
    if !ptr.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: Caller guarantees `ptr` is uniquely owned and came from `Box::into_raw`.
            drop(unsafe { Box::from_raw(ptr) });
        }));
    }
}

/// Steps the cartridge forward by one simulated hour. Returns `1` on success, `0` on null/error.
///
/// # Safety
/// `ptr` must be null or a valid, exclusively synchronized pointer returned by
/// [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_step_hour(ptr: *mut ErisCityCartridge) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `ptr` is valid and exclusively borrowed for this call.
        let c = unsafe { &mut *ptr };
        c.step_seconds(HOUR_SECONDS_U32 as f32);
        1
    }))
    .unwrap_or(0)
}

/// Reports a physical crash on `edge` (`severity` `1..=5`). Returns incident ID or `0` on failure.
///
/// # Safety
/// `ptr` must be null or a valid, exclusively synchronized pointer returned by
/// [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_report_crash(
    ptr: *mut ErisCityCartridge,
    edge: u32,
    driver: u32,
    severity: u8,
) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `ptr` is valid and exclusively borrowed for this call.
        let c = unsafe { &mut *ptr };
        c.state
            .report_incident(
                &c.graph,
                HostIncident::Crash {
                    edge,
                    driver,
                    severity_u8: severity,
                },
                None,
            )
            .map_or(0, |(id, _)| id)
    }))
    .unwrap_or(0)
}

/// Returns the deterministic FNV-1a 64-bit checksum of the cartridge (`0` if `ptr` is null/error).
///
/// # Safety
/// `ptr` must be null or a valid, externally synchronized shared pointer returned by
/// [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_checksum(ptr: *const ErisCityCartridge) -> u64 {
    if ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        c.state.state_checksum()
    }))
    .unwrap_or(0)
}

/// Zero-alloc `NaN`-safe 8-axis culture dot product callable from any C/WASM host.
/// Returns `0.0` if either pointer is null.
///
/// # Safety
/// If non-null, `axes` and `weights` must each point to at least 8 readable `f32` values
/// (unaligned and overlapping pointers are allowed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_culture_eval_8(axes: *const f32, weights: *const f32) -> f32 {
    if axes.is_null() || weights.is_null() {
        return 0.0;
    }
    // SAFETY: Caller guarantees 8 readable `f32` lanes; `read_unaligned` allows overlap/unaligned.
    let a: [f32; CULTURE_AXES] = unsafe { std::ptr::read_unaligned(axes.cast()) };
    // SAFETY: Same contract for `weights`.
    let w: [f32; CULTURE_AXES] = unsafe { std::ptr::read_unaligned(weights.cast()) };
    CultureField { axes: a }.eval(&w)
}

// ---------------------------------------------------------------------------
// v2 C-ABI (explicit status codes, full incidents, readbacks)
// ---------------------------------------------------------------------------

/// Allocates a new ring-city cartridge and stores the handle in `out_ptr`.
///
/// Always writes `null` to `*out_ptr` on failure when `out_ptr` is non-null.
/// Free the returned handle with [`eris_cartridge_free`].
///
/// # Safety
/// `out_ptr` must be null or writable for one `*mut ErisCityCartridge`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_create_v2(
    edges: u32,
    towns: u16,
    treasury_cents: i64,
    merchants_cents: i64,
    households_cents: i64,
    depot_stock: u32,
    out_ptr: *mut *mut ErisCityCartridge,
) -> i32 {
    if out_ptr.is_null() {
        return ERIS_ERR_NULL;
    }
    // SAFETY: Caller guarantees non-null `out_ptr` is writable for one pointer.
    unsafe { std::ptr::write_unaligned(out_ptr, std::ptr::null_mut()) };
    if edges == 0 || edges > MAX_CARTRIDGE_EDGES {
        return ERIS_ERR_INVALID_EDGES;
    }
    guard_ffi_i32(|| {
        let raw = Box::into_raw(new_cartridge_box(
            edges,
            towns,
            treasury_cents,
            merchants_cents,
            households_cents,
            depot_stock,
        ));
        // SAFETY: Caller guarantees non-null `out_ptr` is writable for one pointer.
        unsafe { std::ptr::write_unaligned(out_ptr, raw) };
        ERIS_OK
    })
}

/// Steps the cartridge forward by one simulated hour.
///
/// # Safety
/// `ptr` must be null or a valid, exclusively synchronized pointer returned by
/// [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_step_hour_v2(ptr: *mut ErisCityCartridge) -> i32 {
    if ptr.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid and exclusively borrowed for this call.
        let c = unsafe { &mut *ptr };
        c.step_seconds(HOUR_SECONDS_U32 as f32);
        ERIS_OK
    })
}

/// Reports a physical crash on `edge` (`severity` `1..=5`).
///
/// If `out_incident_id` is non-null, writes the assigned incident ID on success or `0` on failure.
///
/// # Safety
/// - `ptr` must be null or a valid, exclusively synchronized pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_incident_id` must be null or writable for one `u32` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_report_crash_v2(
    ptr: *mut ErisCityCartridge,
    edge: u32,
    driver: u32,
    severity: u8,
    out_incident_id: *mut u32,
) -> i32 {
    // SAFETY: Caller upholds the identical pointer contract documented above.
    unsafe {
        report_incident_v2(
            ptr,
            HostIncident::Crash {
                edge,
                driver,
                severity_u8: severity,
            },
            None,
            out_incident_id,
        )
    }
}

/// Reports a road blockage on `edge`.
///
/// If `out_incident_id` is non-null, writes the assigned incident ID on success or `0` on failure.
///
/// # Safety
/// - `ptr` must be null or a valid, exclusively synchronized pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_incident_id` must be null or writable for one `u32` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_report_road_block(
    ptr: *mut ErisCityCartridge,
    edge: u32,
    severity: u8,
    out_incident_id: *mut u32,
) -> i32 {
    // SAFETY: Caller upholds the identical pointer contract documented above.
    unsafe {
        report_incident_v2(
            ptr,
            HostIncident::RoadBlock {
                edge,
                severity_u8: severity,
            },
            None,
            out_incident_id,
        )
    }
}

/// Reports a supply shortage at `depot_edge` serving `town`.
///
/// Delays are conserved strictly against internal depot stock (`depot_stock_units`).
/// If `out_incident_id` is non-null, writes the assigned incident ID on success or `0` on failure.
///
/// # Safety
/// - `ptr` must be null or a valid, exclusively synchronized pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_incident_id` must be null or writable for one `u32` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_report_supply_shortage(
    ptr: *mut ErisCityCartridge,
    town: u16,
    depot_edge: u32,
    deficit_units: u32,
    out_incident_id: *mut u32,
) -> i32 {
    // SAFETY: Caller upholds the identical pointer contract documented above.
    unsafe {
        report_incident_v2(
            ptr,
            HostIncident::SupplyShortage {
                town,
                depot_edge,
                deficit_units,
            },
            Some(town),
            out_incident_id,
        )
    }
}

/// Applies an empirical reality check (`contradiction` clamped to `[0.0, 1.0]`) to `meme_id`.
///
/// Returns [`ERIS_ERR_INVALID_VALUE`] for non-finite `contradiction` or [`ERIS_ERR_NOT_FOUND`]
/// if no active meme matches `meme_id`.
///
/// # Safety
/// `ptr` must be null or a valid, exclusively synchronized pointer returned by
/// [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_apply_reality_check(
    ptr: *mut ErisCityCartridge,
    meme_id: u32,
    contradiction: f32,
) -> i32 {
    if ptr.is_null() {
        return ERIS_ERR_NULL;
    }
    if !contradiction.is_finite() {
        return ERIS_ERR_INVALID_VALUE;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid and exclusively borrowed for this call.
        let c = unsafe { &mut *ptr };
        if c.state.media.apply_reality_check(meme_id, contradiction) {
            ERIS_OK
        } else {
            ERIS_ERR_NOT_FOUND
        }
    })
}

/// Writes the deterministic FNV-1a 64-bit state checksum to `out_checksum`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_checksum` must be null or writable for one `u64` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_checksum_v2(
    ptr: *const ErisCityCartridge,
    out_checksum: *mut u64,
) -> i32 {
    if ptr.is_null() || out_checksum.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        let checksum = c.state.state_checksum();
        // SAFETY: Caller guarantees `out_checksum` is writable for `u64` and non-overlapping.
        unsafe { std::ptr::write_unaligned(out_checksum, checksum) };
        ERIS_OK
    })
}

/// Writes the total number of road edges in the cartridge graph to `out_edges`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_edges` must be null or writable for one `u32` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_edge_count(
    ptr: *const ErisCityCartridge,
    out_edges: *mut u32,
) -> i32 {
    if ptr.is_null() || out_edges.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        let edges = u32::try_from(c.graph.edge_count()).unwrap_or(u32::MAX);
        // SAFETY: Caller guarantees `out_edges` is writable for `u32` and non-overlapping.
        unsafe { std::ptr::write_unaligned(out_edges, edges) };
        ERIS_OK
    })
}

/// Writes the current BPR congestion value (`[0.0, 0.99]`) for `edge` to `out_congestion`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_congestion` must be null or writable for one `f32` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_edge_congestion(
    ptr: *const ErisCityCartridge,
    edge: u32,
    out_congestion: *mut f32,
) -> i32 {
    if ptr.is_null() || out_congestion.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        let Some(flow) = c.state.traffic.edges.get(edge as usize) else {
            return ERIS_ERR_OOB_EDGE;
        };
        // SAFETY: Caller guarantees `out_congestion` is writable for `f32` and non-overlapping.
        unsafe { std::ptr::write_unaligned(out_congestion, flow.congestion) };
        ERIS_OK
    })
}

/// Writes the total currently delayed depot stock units to `out_units`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_units` must be null or writable for one `u32` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_delayed_units(
    ptr: *const ErisCityCartridge,
    out_units: *mut u32,
) -> i32 {
    if ptr.is_null() || out_units.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        // SAFETY: Caller guarantees `out_units` is writable for `u32` and non-overlapping.
        unsafe { std::ptr::write_unaligned(out_units, c.state.ledger.delayed_units) };
        ERIS_OK
    })
}

/// Writes the zero-sum supply ledger drift (clamped from `i128` to `i64::MIN..=i64::MAX`)
/// to `out_delta`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_delta` must be null or writable for one `i64` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_ledger_delta_cents(
    ptr: *const ErisCityCartridge,
    out_delta: *mut i64,
) -> i32 {
    if ptr.is_null() || out_delta.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        let delta = c
            .state
            .ledger
            .delta_cents()
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        // SAFETY: Caller guarantees `out_delta` is writable for `i64` and non-overlapping.
        unsafe { std::ptr::write_unaligned(out_delta, delta) };
        ERIS_OK
    })
}

/// Writes the number of active memes in `town` to `out_count`.
///
/// Returns [`ERIS_OK`] with `0` for valid empty town buckets, or [`ERIS_ERR_INVALID_TOWN`]
/// if `town >= towns`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_count` must be null or writable for one `u32` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_active_meme_count(
    ptr: *const ErisCityCartridge,
    town: u16,
    out_count: *mut u32,
) -> i32 {
    if ptr.is_null() || out_count.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        if town >= c.towns {
            return ERIS_ERR_INVALID_TOWN;
        }
        let count = u32::try_from(c.state.media.active_in(town).len()).unwrap_or(u32::MAX);
        // SAFETY: Caller guarantees `out_count` is writable for `u32` and non-overlapping.
        unsafe { std::ptr::write_unaligned(out_count, count) };
        ERIS_OK
    })
}

/// Writes the stable meme ID of active meme `index` in `town` to `out_meme_id`.
///
/// Use this ID with [`eris_cartridge_apply_reality_check`]; incident IDs can diverge
/// when repeated reports coalesce into an existing meme.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_meme_id` must be null or writable for one `u32` and must not overlap `ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_active_meme_id(
    ptr: *const ErisCityCartridge,
    town: u16,
    index: u32,
    out_meme_id: *mut u32,
) -> i32 {
    if ptr.is_null() || out_meme_id.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        if town >= c.towns {
            return ERIS_ERR_INVALID_TOWN;
        }
        let Some(meme) = c.state.media.active_in(town).get(index as usize) else {
            return ERIS_ERR_NOT_FOUND;
        };
        // SAFETY: Caller guarantees `out_meme_id` is writable for `u32` and non-overlapping.
        unsafe { std::ptr::write_unaligned(out_meme_id, meme.id) };
        ERIS_OK
    })
}

/// Copies the UTF-8 headline bytes (without null terminator) of active meme `index` in `town`
/// into `out_buf`.
///
/// Always writes the required byte length to `*out_len` when `out_len` is non-null (`0` on
/// invalid handle/town/index). Pass `out_buf = NULL, buf_cap = 0` to probe the required length
/// (returns [`ERIS_ERR_BUFFER_TOO_SMALL`] with `*out_len` set for non-empty headlines).
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - If non-null, `out_buf` must be writable for `buf_cap` bytes and must not overlap `ptr`
///   or `out_len`.
/// - If non-null, `out_len` must be writable for one `usize` and must not overlap `ptr`
///   or `out_buf`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_active_meme_headline(
    ptr: *const ErisCityCartridge,
    town: u16,
    index: u32,
    out_buf: *mut u8,
    buf_cap: usize,
    out_len: *mut usize,
) -> i32 {
    if !out_len.is_null() {
        // SAFETY: Caller guarantees non-null `out_len` is writable for `usize`.
        unsafe { std::ptr::write_unaligned(out_len, 0) };
    }
    if ptr.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        if town >= c.towns {
            return ERIS_ERR_INVALID_TOWN;
        }
        let Some(meme) = c.state.media.active_in(town).get(index as usize) else {
            return ERIS_ERR_NOT_FOUND;
        };
        let bytes = meme.headline.as_bytes();
        if !out_len.is_null() {
            // SAFETY: Caller guarantees non-null `out_len` is writable for `usize`
            // and does not overlap `ptr` or `out_buf`.
            unsafe { std::ptr::write_unaligned(out_len, bytes.len()) };
        }
        if buf_cap < bytes.len() {
            return ERIS_ERR_BUFFER_TOO_SMALL;
        }
        if out_buf.is_null() && !bytes.is_empty() {
            return ERIS_ERR_NULL;
        }
        if !bytes.is_empty() {
            // SAFETY: `out_buf` is non-null, writable for `buf_cap >= bytes.len()` bytes,
            // and caller guarantees it does not overlap `ptr` (source string bytes).
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len()) };
        }
        ERIS_OK
    })
}

/// Projects all active memes for `town` onto 8 `f32` [`CultureField`] lanes and writes them
/// to `out_axes`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_axes` must be null or writable for at least 8 contiguous `f32` values (32 bytes)
///   and must not overlap `ptr` (unaligned pointers are allowed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_culture_field_for_town(
    ptr: *const ErisCityCartridge,
    town: u16,
    out_axes: *mut f32,
) -> i32 {
    if ptr.is_null() || out_axes.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        if town >= c.towns {
            return ERIS_ERR_INVALID_TOWN;
        }
        let field = CultureField::from_memes(c.state.media.active_in(town));
        // SAFETY: Caller guarantees `out_axes` is writable for 8 `f32` lanes (32 bytes)
        // and non-overlapping; `write_unaligned` permits unaligned buffers.
        unsafe { std::ptr::write_unaligned(out_axes.cast::<[f32; CULTURE_AXES]>(), field.axes) };
        ERIS_OK
    })
}

// ---------------------------------------------------------------------------
// v3 C-ABI (exact DualCultureField, inline traits eval, crowd acoustics, barge-in)
// ---------------------------------------------------------------------------

/// Projects all active memes for `town` onto 8 `f32` [`DualCultureField`] channels
/// and writes them to `out_channels`.
///
/// Channel layout: `[pos_interrupt, pos_ad, pos_rumor, pos_cultural, neg_backlash,
/// active_load, mean_freshness, interrupt_ratio]`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_channels` must be null or writable for at least `DUAL_CULTURE_LANES` (8)
///   contiguous `f32` values (32 bytes) and must not overlap `ptr` (unaligned pointers
///   are allowed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_dual_culture_for_town(
    ptr: *const ErisCityCartridge,
    town: u16,
    out_channels: *mut f32,
) -> i32 {
    if ptr.is_null() || out_channels.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        if town >= c.towns {
            return ERIS_ERR_INVALID_TOWN;
        }
        let field = DualCultureField::from_town(&c.state.media, town);
        // SAFETY: Caller guarantees `out_channels` is writable for `DUAL_CULTURE_LANES` (8)
        // `f32` lanes (32 bytes) and non-overlapping; `write_unaligned` permits unaligned buffers.
        unsafe {
            std::ptr::write_unaligned(
                out_channels.cast::<[f32; DUAL_CULTURE_LANES]>(),
                field.channels,
            );
        }
        ERIS_OK
    })
}

/// Zero-alloc `NaN`-safe exact 5-lane [`DualCultureField`] evaluation callable from
/// any C/WASM host. Returns `0.0` if either pointer is null.
///
/// Reads only the first `DUAL_PROFILE_LANES` (5) `f32` channels (`[pos_interrupt,
/// pos_ad, pos_rumor, pos_cultural, neg_backlash]`) from `channels`, so callers may
/// soundly pass either a full 8-float [`DualCultureField::channels`] buffer (from
/// [`eris_cartridge_dual_culture_for_town`]) or a compact 5-float buffer.
///
/// # Safety
/// - If non-null, `channels` must point to at least `DUAL_PROFILE_LANES` (5) readable
///   `f32` values (20 bytes); passing an 8-`f32` `DualCultureField::channels` buffer
///   (32 bytes) is also sound.
/// - If non-null, `profile` must point to at least `DUAL_PROFILE_LANES` (5) readable
///   `f32` values (20 bytes).
/// - Unaligned and overlapping pointers (including `channels == profile`) are allowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_dual_culture_eval_5(
    channels: *const f32,
    profile: *const f32,
) -> f32 {
    if channels.is_null() || profile.is_null() {
        return 0.0;
    }
    // SAFETY: Caller guarantees at least `DUAL_PROFILE_LANES` (5) readable `f32` lanes;
    // `read_unaligned` permits unaligned and overlapping pointers.
    let c: [f32; DUAL_PROFILE_LANES] = unsafe { std::ptr::read_unaligned(channels.cast()) };
    // SAFETY: Same contract for `profile`.
    let p: [f32; DUAL_PROFILE_LANES] = unsafe { std::ptr::read_unaligned(profile.cast()) };
    let field = DualCultureField {
        channels: [c[0], c[1], c[2], c[3], c[4], 0.0, 0.0, 0.0],
    };
    field.eval(&p)
}

/// Zero-alloc `NaN`-safe inline [`DualCultureField`] evaluation directly from
/// 4 resident trait bytes (`0..=255`). Returns `0.0` if `channels` is null.
///
/// Reads only the first `DUAL_PROFILE_LANES` (5) `f32` channels from `channels`, so
/// callers may soundly pass either a full 8-float [`DualCultureField::channels`] buffer
/// or a compact 5-float buffer.
///
/// # Safety
/// - If non-null, `channels` must point to at least `DUAL_PROFILE_LANES` (5) readable
///   `f32` values (20 bytes); passing an 8-`f32` `DualCultureField::channels` buffer
///   (32 bytes) is also sound.
/// - Unaligned pointers are allowed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_dual_culture_eval_traits(
    channels: *const f32,
    skepticism: u8,
    social: u8,
    status: u8,
    impulsive: u8,
) -> f32 {
    if channels.is_null() {
        return 0.0;
    }
    // SAFETY: Caller guarantees at least `DUAL_PROFILE_LANES` (5) readable `f32` lanes;
    // `read_unaligned` permits unaligned buffers.
    let c: [f32; DUAL_PROFILE_LANES] = unsafe { std::ptr::read_unaligned(channels.cast()) };
    let field = DualCultureField {
        channels: [c[0], c[1], c[2], c[3], c[4], 0.0, 0.0, 0.0],
    };
    let traits = PersonaTraits {
        skepticism,
        social,
        status,
        impulsive,
        town: 0,
        salt: 0,
    };
    field.eval_traits(traits)
}

/// Writes the closed-loop crowd ambient noise floor (`ambient_db_spl`) for `town`
/// given `total_people` and listener `distance_m` to `out_ambient_db`.
///
/// Returns [`ERIS_ERR_INVALID_VALUE`] for non-finite `distance_m` (`NaN` or `±inf`).
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_ambient_db` must be null or writable for one `f32` and must not overlap `ptr`
///   (unaligned pointers are allowed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_town_ambient_db(
    ptr: *const ErisCityCartridge,
    town: u16,
    total_people: u32,
    distance_m: f32,
    out_ambient_db: *mut f32,
) -> i32 {
    if ptr.is_null() || out_ambient_db.is_null() {
        return ERIS_ERR_NULL;
    }
    if !distance_m.is_finite() {
        return ERIS_ERR_INVALID_VALUE;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        if town >= c.towns {
            return ERIS_ERR_INVALID_TOWN;
        }
        let db = c
            .state
            .town_acoustic_profile(&c.graph, town, total_people, distance_m)
            .ambient_db_spl;
        // SAFETY: Caller guarantees `out_ambient_db` is writable for `f32` and non-overlapping;
        // `write_unaligned` permits unaligned buffers.
        unsafe { std::ptr::write_unaligned(out_ambient_db, db) };
        ERIS_OK
    })
}

/// Writes the number of live, non-debunked breaking alerts (`barge_in`) in `town`
/// to `out_count`.
///
/// Counts active entries in `town` where `kind.is_interrupt()` and `sentiment` is
/// finite and `>= 0.0`.
///
/// # Safety
/// - `ptr` must be null or a valid, externally synchronized shared pointer returned by
///   [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
/// - `out_count` must be null or writable for one `u32` and must not overlap `ptr`
///   (unaligned pointers are allowed).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_barge_in_count(
    ptr: *const ErisCityCartridge,
    town: u16,
    out_count: *mut u32,
) -> i32 {
    if ptr.is_null() || out_count.is_null() {
        return ERIS_ERR_NULL;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid for shared read during this call.
        let c = unsafe { &*ptr };
        if town >= c.towns {
            return ERIS_ERR_INVALID_TOWN;
        }
        let count = c
            .state
            .media
            .active_in(town)
            .iter()
            .filter(|m| m.kind.is_interrupt() && m.sentiment.is_finite() && m.sentiment >= 0.0)
            .count();
        let count_u32 = u32::try_from(count).unwrap_or(u32::MAX);
        // SAFETY: Caller guarantees `out_count` is writable for `u32` and non-overlapping;
        // `write_unaligned` permits unaligned buffers.
        unsafe { std::ptr::write_unaligned(out_count, count_u32) };
        ERIS_OK
    })
}

// ---------------------------------------------------------------------------
// v3.1 C-ABI (sub-hour stepping, bounded Time-Crystal counterfactual forecast)
// ---------------------------------------------------------------------------

/// Advances the cartridge forward by a bounded finite duration `dt_seconds`.
///
/// Whole hours crossed during `dt_seconds` run traffic, `media.decay_hour()`,
/// and hour/day rollover identically to [`eris_cartridge_step_hour_v2`].
/// Sub-hour remainders accumulate across calls so `2 × 1800.0` matches one
/// full hour exactly.
///
/// Returns [`ERIS_ERR_NULL`] for a null handle and [`ERIS_ERR_INVALID_VALUE`]
/// when `dt_seconds` is non-finite (`NaN`/`±inf`), negative, or exceeds
/// 31 simulated days (`2_678_400.0` seconds). `0.0` and `-0.0` are no-ops
/// returning [`ERIS_OK`].
///
/// # Safety
/// `ptr` must be null or a valid, exclusively synchronized pointer returned by
/// [`eris_cartridge_new`] or [`eris_cartridge_create_v2`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_step_seconds(
    ptr: *mut ErisCityCartridge,
    dt_seconds: f32,
) -> i32 {
    if ptr.is_null() {
        return ERIS_ERR_NULL;
    }
    if !dt_seconds.is_finite() || dt_seconds < 0.0 || dt_seconds > MAX_STEP_SECONDS {
        return ERIS_ERR_INVALID_VALUE;
    }
    if dt_seconds == 0.0 {
        return ERIS_OK;
    }
    guard_ffi_i32(|| {
        // SAFETY: Caller guarantees `ptr` is valid and exclusively borrowed for this call.
        let c = unsafe { &mut *ptr };
        c.step_seconds(dt_seconds);
        ERIS_OK
    })
}

/// Runs a bounded, deterministic [`TimeCrystalTimeline`] counterfactual forecast
/// over `quarters` quarters (`1..=MAX_FORECAST_QUARTERS`) for `days` simulated days
/// and writes the 72-byte [`ErisForecastResult`] summary to `out_result`.
///
/// Applies optional zero-sum `TreasuryStimulus` (`stimulus_per_quarter_cents`) and
/// `CitywideRationShock` (`ration_loss_units`) interventions to the forked branch
/// while leaving the baseline branch unshocked.
///
/// Returns [`ERIS_ERR_NULL`] if `out_result` is null and [`ERIS_ERR_INVALID_VALUE`]
/// if `quarters == 0 || quarters > MAX_FORECAST_QUARTERS`.
///
/// # Safety
/// `out_result` must be null or writable for one [`ErisForecastResult`] (72 bytes;
/// unaligned buffers are allowed via `write_unaligned`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_time_crystal_forecast(
    quarters: u32,
    pop_per_quarter: u32,
    days: u32,
    stimulus_per_quarter_cents: i64,
    ration_loss_units: u32,
    out_result: *mut ErisForecastResult,
) -> i32 {
    if out_result.is_null() {
        return ERIS_ERR_NULL;
    }
    if quarters == 0 || quarters > MAX_FORECAST_QUARTERS {
        return ERIS_ERR_INVALID_VALUE;
    }
    guard_ffi_i32(|| {
        let city = TimeCrystalCity::metropolis(quarters as usize, pop_per_quarter);
        let timeline = TimeCrystalTimeline::new(city);
        let schedule = EventSchedule::default();
        let mut shocks = Vec::with_capacity(2);
        if stimulus_per_quarter_cents != 0 {
            shocks.push(CounterfactualShock::TreasuryStimulus {
                per_quarter_cents: stimulus_per_quarter_cents,
            });
        }
        if ration_loss_units != 0 {
            shocks.push(CounterfactualShock::CitywideRationShock {
                units_lost: ration_loss_units,
            });
        }
        let (baseline_end, _fork_end, diff) =
            timeline.simulate_counterfactual(days, &schedule, &shocks);
        let final_population = baseline_end.total_population();
        let timeline_checksum = TimeCrystalTimeline::new(baseline_end).checksum();
        let clamp_i128 = |v: i128| v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let result = ErisForecastResult {
            final_population,
            baseline_cash_drift_cents: clamp_i128(diff.baseline_cash_drift),
            fork_cash_drift_cents: clamp_i128(diff.fork_cash_drift),
            delta_households_cents: clamp_i128(diff.delta_households_cents),
            delta_merchants_cents: clamp_i128(diff.delta_merchants_cents),
            delta_food_stock: clamp_i128(diff.delta_food_stock),
            delta_shortages: diff.delta_shortages,
            timeline_checksum,
            final_day: diff.baseline_day,
            quarters,
        };
        // SAFETY: Caller guarantees `out_result` is writable for `ErisForecastResult`
        // (72 bytes); `write_unaligned` permits unaligned buffers.
        unsafe { std::ptr::write_unaligned(out_result, result) };
        ERIS_OK
    })
}
