// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Moonshot 5 — **Zero-Renderer Any-Game City Cartridge** (`extern "C"` ABI).
//!
//! Exposes `foreplay-eris::society` across a minimal opaque C-ABI handle so
//! Unity, Godot, Unreal, C/C++, Python, or WASM hosts can embed a living city
//! safely (`MAX_CARTRIDGE_EDGES` cap + `catch_unwind` firewall so Rust never
//! unwinds across `extern "C"`).

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::SocietyState;
use super::culture_field::{CULTURE_AXES, CultureField};
use super::host::{HostIncident, SimpleRoadGraph};
use super::traffic::SupplyLedger;

/// Hard allocation cap preventing `isize::MAX` overflow (`wasm32`) or OOM DoS.
pub const MAX_CARTRIDGE_EDGES: u32 = 1_000_000;

/// Opaque handle owned by an external C/WASM/engine host.
#[derive(Debug)]
pub struct ErisCityCartridge {
    graph: SimpleRoadGraph,
    pub state: SocietyState,
}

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
        let graph = SimpleRoadGraph::ring(edges as usize, towns);
        let ledger =
            SupplyLedger::new(treasury_cents, merchants_cents, households_cents, depot_stock);
        let state = SocietyState::new(&graph, ledger);
        Box::into_raw(Box::new(ErisCityCartridge { graph, state }))
    })
    .unwrap_or(std::ptr::null_mut())
}

/// Frees a cartridge previously returned by [`eris_cartridge_new`].
///
/// # Safety
/// `ptr` must be null or a unique, live, non-aliased pointer originally returned
/// by [`eris_cartridge_new`] (matching allocator, freed at most once, externally synchronized).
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
/// `ptr` must be null or a valid, exclusively synchronized pointer returned by [`eris_cartridge_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eris_cartridge_step_hour(ptr: *mut ErisCityCartridge) -> u32 {
    if ptr.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `ptr` is valid and exclusively borrowed for this call.
        let c = unsafe { &mut *ptr };
        c.state.step_hour(&c.graph);
        1
    }))
    .unwrap_or(0)
}

/// Reports a physical crash on `edge` (`severity` `1..=5`). Returns incident ID or `0` on failure.
///
/// # Safety
/// `ptr` must be null or a valid, exclusively synchronized pointer returned by [`eris_cartridge_new`].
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
/// `ptr` must be null or a valid, externally synchronized shared pointer returned by [`eris_cartridge_new`].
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
