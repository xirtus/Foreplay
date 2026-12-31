// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Macro↔Micro causal road & traffic bridge (`EdgeFlow` + resident `DriverState`).
//!
//! Replaces unowned random traffic drivers with real resident IDs carrying
//! driving motivations (`LateForShift`, `Drunk`, `Tired`, `Panic`, `Routine`).
//! Uses real [`RoadGraph::edge_neighbors`] routing, BFS `promote_nearest`,
//! decaying 8-byte `bad_hours`, clearing dispatches, and overflow-safe
//! zero-sum [`SupplyLedger`] accounting.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use super::host::{BodyBridge, DispatchKind, HostIncident, RoadGraph};

/// Why a resident is behind the wheel (no dice-only "fast driver").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriverReason {
    Routine,
    LateForShift,
    Drunk,
    Tired,
    Panic,
    SupplyRun,
    Emergency,
}

/// Compact driver state owned by a real resident `Id`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriverState {
    pub resident: u32,
    pub edge: u32,
    pub origin_place: u32,
    pub dest_place: u32,
    pub bold: f32,
    pub hot: f32,
    pub diligent: f32,
    pub able: f32,
    pub drunk: f32,
    pub tired: f32,
    pub late: bool,
    pub panicked: bool,
    pub belt: bool,
    pub reason: DriverReason,
    /// Metres traversed along `edge` since entering it (`0.0 <= edge_progress_m < edge_len`).
    pub edge_progress_m: f32,
}

impl DriverState {
    /// Derives a resident driver deterministically from their real state.
    #[must_use]
    pub fn from_resident(
        resident: u32,
        edge: u32,
        origin_place: u32,
        dest_place: u32,
        drunk: f32,
        tired: f32,
        late: bool,
        panicked: bool,
    ) -> Self {
        let mut h = u64::from(resident).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD6E8_FEB8_6659_FD93;
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        let u = |shift: u32| ((h >> shift) & 0xFF) as f32 / 255.0;
        let drunk = if drunk.is_finite() { drunk.clamp(0.0, 1.0) } else { 0.0 };
        let tired = if tired.is_finite() { tired.clamp(0.0, 1.0) } else { 0.0 };
        let diligent = u(16);
        let reason = if panicked {
            DriverReason::Panic
        } else if drunk > 0.25 {
            DriverReason::Drunk
        } else if late {
            DriverReason::LateForShift
        } else if tired > 0.65 {
            DriverReason::Tired
        } else {
            DriverReason::Routine
        };
        Self {
            resident,
            edge,
            origin_place,
            dest_place,
            bold: u(0),
            hot: u(8),
            diligent,
            able: 0.5 + 0.5 * u(24),
            drunk,
            tired,
            late,
            panicked,
            belt: drunk < 0.35 && (diligent > 0.25 || u(32) > 0.15),
            reason,
            edge_progress_m: 0.0,
        }
    }

    #[must_use]
    pub fn risk_score(&self) -> f32 {
        let base = 0.05 + 0.15 * self.hot + 0.10 * (1.0 - self.able);
        let penalty = self.drunk * 0.60
            + self.tired * 0.30
            + if self.late { 0.20 } else { 0.0 }
            + if self.panicked { 0.35 } else { 0.0 };
        (base + penalty).clamp(0.0, 1.0)
    }

    #[must_use]
    pub fn urgency_speed_scale(&self) -> f32 {
        let mut s = 0.90 + 0.20 * self.bold;
        if self.late {
            s += 0.16;
        }
        if self.panicked {
            s += 0.28;
        }
        if self.tired > 0.65 {
            s -= 0.15;
        }
        s.clamp(0.55, 1.45)
    }
}

/// Per-edge macro traffic flow + 8-byte plain `bad_hours` memory (beats Soma!).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EdgeFlow {
    pub vehicles: u32,
    pub capacity: u32,
    pub free_speed_mps: f32,
    pub blocked_vehicles: u32,
    pub congestion: f32,
    /// 8 × 3-hour circadian risk memory (`0..=255`), matching `living::danger.rs`.
    pub bad_hours: [u8; 8],
}

impl EdgeFlow {
    /// Highway Capacity Manual-style BPR curve: blocked capacity shrinks the
    /// denominator so a lane-closing crash realistically drops speed even at
    /// moderate volume.
    pub fn recompute(&mut self) {
        let cap = self.capacity.max(1) as f32;
        let eff_cap = self.capacity.saturating_sub(self.blocked_vehicles).max(1) as f32;
        let load = (self.vehicles.saturating_add(self.blocked_vehicles)) as f32 / eff_cap.min(cap);
        let x2 = load * load;
        let factor = 1.0 + 0.15 * x2 * x2;
        self.congestion = if factor.is_finite() {
            (1.0 - 1.0 / factor).clamp(0.0, 0.99)
        } else {
            0.99
        };
    }

    #[must_use]
    pub fn current_speed_mps(&self) -> f32 {
        let free = if self.free_speed_mps.is_finite() && self.free_speed_mps > 0.0 {
            self.free_speed_mps
        } else {
            13.9
        };
        (free * (1.0 - self.congestion)).max(1.0)
    }

    pub fn record_bad_hour(&mut self, hour: u8, severity: u8) {
        let bin = ((hour % 24) / 3) as usize;
        self.bad_hours[bin] = self.bad_hours[bin].saturating_add(severity);
    }

    pub fn decay_bad_hours(&mut self, amount: u8) {
        for b in &mut self.bad_hours {
            *b = b.saturating_sub(amount);
        }
    }

    #[must_use]
    pub fn hazard_at(&self, hour: u8) -> f32 {
        let bin = ((hour % 24) / 3) as usize;
        f32::from(self.bad_hours[bin]) / 255.0
    }
}

/// Active emergency or freight unit clearing an incident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchOrder {
    pub incident_id: u32,
    pub kind: DispatchKind,
    pub target_edge: u32,
    pub eta_seconds: u32,
    /// Vehicles of blockage cleared when this unit completes.
    pub clears_blockage: u32,
    /// Delayed stock units cleared when a `Freight` dispatch arrives.
    pub clears_deficit: u32,
}

/// Overflow-safe zero-sum supply & cash ledger (`delta_cents() == 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SupplyLedger {
    pub initial_total_cents: i128,
    pub city_treasury_cents: i64,
    pub merchants_cents: i64,
    pub households_cents: i64,
    pub depot_stock_units: u32,
    pub delayed_units: u32,
}

impl SupplyLedger {
    #[must_use]
    pub const fn new(treasury: i64, merchants: i64, households: i64, stock: u32) -> Self {
        Self {
            initial_total_cents: treasury as i128 + merchants as i128 + households as i128,
            city_treasury_cents: treasury,
            merchants_cents: merchants,
            households_cents: households,
            depot_stock_units: stock,
            delayed_units: 0,
        }
    }

    /// Total conservation drift in `i128` (must always be `0`).
    #[must_use]
    pub const fn delta_cents(&self) -> i128 {
        (self.city_treasury_cents as i128
            + self.merchants_cents as i128
            + self.households_cents as i128)
            - self.initial_total_cents
    }

    pub fn pay_household_to_merchant(&mut self, cents: i64) -> bool {
        if cents < 0 {
            return false;
        }
        let (Some(h), Some(m)) = (
            self.households_cents.checked_sub(cents),
            self.merchants_cents.checked_add(cents),
        ) else {
            return false;
        };
        if h < 0 {
            return false;
        }
        self.households_cents = h;
        self.merchants_cents = m;
        true
    }

    pub fn pay_treasury_to_merchant(&mut self, cents: i64) -> bool {
        if cents < 0 {
            return false;
        }
        let (Some(t), Some(m)) = (
            self.city_treasury_cents.checked_sub(cents),
            self.merchants_cents.checked_add(cents),
        ) else {
            return false;
        };
        if t < 0 {
            return false;
        }
        self.city_treasury_cents = t;
        self.merchants_cents = m;
        true
    }
}

/// Compact macro traffic simulator over any [`RoadGraph`].
#[derive(Clone, Debug)]
pub struct MacroTraffic {
    pub edges: Vec<EdgeFlow>,
    pub drivers: Vec<DriverState>,
    pub dispatches: Vec<DispatchOrder>,
    pub late_shift_events: u32,
    pub supply_delay_events: u32,
    pub resolved_dispatches: u32,
    pub next_incident_id: u32,
    /// Sub-1800s remainder accumulated across calls for continuous `bad_hours` decay.
    pub decay_remainder_s: u32,
}

impl Default for MacroTraffic {
    fn default() -> Self {
        Self {
            edges: Vec::new(),
            drivers: Vec::new(),
            dispatches: Vec::new(),
            late_shift_events: 0,
            supply_delay_events: 0,
            resolved_dispatches: 0,
            next_incident_id: 1,
            decay_remainder_s: 0,
        }
    }
}

impl MacroTraffic {
    #[must_use]
    pub fn from_graph(graph: &impl RoadGraph) -> Self {
        let n = graph.edge_count();
        let edges = (0..n)
            .map(|i| EdgeFlow {
                vehicles: 0,
                capacity: graph.edge_capacity(i as u32),
                free_speed_mps: graph.edge_speed_mps(i as u32),
                blocked_vehicles: 0,
                congestion: 0.0,
                bad_hours: [0; 8],
            })
            .collect();
        Self {
            edges,
            ..Self::default()
        }
    }

    /// Adds a resident driver onto `driver.edge`. Returns `false` if `edge` is out of bounds.
    pub fn add_driver(&mut self, driver: DriverState) -> bool {
        let Some(e) = self.edges.get_mut(driver.edge as usize) else {
            return false;
        };
        e.vehicles = e.vehicles.saturating_add(1);
        e.recompute();
        self.drivers.push(driver);
        true
    }

    /// Processes a physical incident and produces its full causal chain:
    /// congestion, 8-byte `bad_hours`, late-shift/supply-delay counters, and
    /// emergency dispatches. Returns `None` if target edge is out of bounds.
    pub fn apply_incident(
        &mut self,
        incident: HostIncident,
        hour: u8,
        bridge: Option<&mut dyn BodyBridge>,
    ) -> Option<(u32, usize)> {
        let target_edge = match incident {
            HostIncident::Crash { edge, .. }
            | HostIncident::RoadBlock { edge, .. }
            | HostIncident::Fire { edge, .. }
            | HostIncident::SupplyShortage { depot_edge: edge, .. } => edge,
        };
        if (target_edge as usize) >= self.edges.len() {
            return None;
        }
        let inc_id = self.next_incident_id;
        self.next_incident_id = self.next_incident_id.wrapping_add(1).max(1);
        let mut added = 0usize;
        let mut bridge_opt = bridge;
        let mut push_dispatch =
            |kind: DispatchKind, edge: u32, eta: u32, clears_b: u32, clears_d: u32| {
                self.dispatches.push(DispatchOrder {
                    incident_id: inc_id,
                    kind,
                    target_edge: edge,
                    eta_seconds: eta,
                    clears_blockage: clears_b,
                    clears_deficit: clears_d,
                });
                if let Some(br) = bridge_opt.as_deref_mut() {
                    br.on_dispatch(kind, edge, inc_id);
                }
                added += 1;
            };
        match incident {
            HostIncident::Crash { edge, driver: _, severity_u8 } => {
                let e = &mut self.edges[edge as usize];
                let block = u32::from(severity_u8.max(1)) * 2 + e.capacity / 2;
                e.blocked_vehicles = e.blocked_vehicles.saturating_add(block);
                e.record_bad_hour(hour, severity_u8.saturating_mul(24).max(16));
                e.recompute();
                if e.congestion > 0.35 {
                    self.late_shift_events = self.late_shift_events.saturating_add(e.vehicles.max(1));
                    self.supply_delay_events = self.supply_delay_events.saturating_add(1);
                }
                push_dispatch(DispatchKind::Police, edge, 180, block / 4, 0);
                push_dispatch(DispatchKind::Ems, edge, 210, 0, 0);
                push_dispatch(DispatchKind::Tow, edge, 420, block - block / 4, 0);
            }
            HostIncident::RoadBlock { edge, severity_u8 } => {
                let e = &mut self.edges[edge as usize];
                let block = e.capacity;
                e.blocked_vehicles = e.blocked_vehicles.saturating_add(block);
                e.record_bad_hour(hour, severity_u8.saturating_mul(16).max(12));
                e.recompute();
                self.late_shift_events = self.late_shift_events.saturating_add(e.vehicles);
                push_dispatch(DispatchKind::Police, edge, 240, block, 0);
            }
            HostIncident::SupplyShortage { depot_edge, deficit_units, .. } => {
                self.supply_delay_events = self.supply_delay_events.saturating_add(deficit_units.max(1));
                push_dispatch(DispatchKind::Freight, depot_edge, 600, 0, deficit_units);
            }
            HostIncident::Fire { edge, severity_u8 } => {
                let e = &mut self.edges[edge as usize];
                let block = e.capacity;
                e.blocked_vehicles = e.blocked_vehicles.saturating_add(block);
                e.record_bad_hour(hour, severity_u8.saturating_mul(32).max(24));
                e.recompute();
                self.late_shift_events = self.late_shift_events.saturating_add(e.vehicles);
                push_dispatch(DispatchKind::FireDept, edge, 160, block, 0);
                push_dispatch(DispatchKind::Ems, edge, 200, 0, 0);
                push_dispatch(DispatchKind::Police, edge, 180, 0, 0);
            }
        }
        Some((inc_id, added))
    }

    /// Chooses the safest/fastest neighboring detour edge at `hour`, avoiding
    /// congested lanes and memorized `bad_hours`.
    #[must_use]
    pub fn detour_edge(&self, graph: &impl RoadGraph, current_edge: u32, hour: u8) -> u32 {
        let mut best_edge = current_edge;
        let mut best_cost = f32::INFINITY;
        for &cand in std::iter::once(&current_edge).chain(graph.edge_neighbors(current_edge)) {
            let Some(e) = self.edges.get(cand as usize) else {
                continue;
            };
            let cost = graph.edge_length_m(cand) / e.current_speed_mps() + e.hazard_at(hour) * 40.0;
            if cost < best_cost {
                best_cost = cost;
                best_edge = cand;
            }
        }
        best_edge
    }

    /// Advances dispatches, clears resolved blockages & freight deficits,
    /// decays `bad_hours`, and moves drivers strictly along `RoadGraph::edge_neighbors`.
    pub fn step_edges(&mut self, graph: &impl RoadGraph, hour: u8, dt_seconds: u32, ledger: &mut SupplyLedger) {
        if self.edges.is_empty() {
            return;
        }
        // 1. Tick & resolve completed emergency / freight dispatches.
        let mut i = 0;
        while i < self.dispatches.len() {
            let d = &mut self.dispatches[i];
            d.eta_seconds = d.eta_seconds.saturating_sub(dt_seconds);
            if d.eta_seconds == 0 {
                let done = self.dispatches.swap_remove(i);
                self.resolved_dispatches = self.resolved_dispatches.saturating_add(1);
                if let Some(e) = self.edges.get_mut(done.target_edge as usize) {
                    e.blocked_vehicles = e.blocked_vehicles.saturating_sub(done.clears_blockage);
                }
                if done.clears_deficit > 0 {
                    let cleared = done.clears_deficit.min(ledger.delayed_units);
                    ledger.delayed_units -= cleared;
                    ledger.depot_stock_units = ledger.depot_stock_units.saturating_add(cleared);
                }
            } else {
                i += 1;
            }
        }
        // 2. Decay circadian bad-hour memory gently (~2 units/hour), accumulating sub-1800s remainders.
        let total_s = u64::from(self.decay_remainder_s).saturating_add(u64::from(dt_seconds));
        let decay = (total_s / 1_800).min(255) as u8;
        self.decay_remainder_s = (total_s % 1_800) as u32;
        if decay > 0 {
            for e in &mut self.edges {
                e.decay_bad_hours(decay);
            }
        }
        // 3. Recompute edge speeds before moving drivers.
        for e in &mut self.edges {
            e.recompute();
        }
        // 4. Advance drivers strictly along graph neighbors scaled by elapsed simulation time.
        //    Edge speeds, congestion, bad_hours, and neighbor lists are frozen across this pass,
        //    so we precompute an O(E) cache once and collapse periodic ρ-orbits in O(1) hops.
        if dt_seconds > 0 && !self.drivers.is_empty() {
            const MAX_HOPS_PER_STEP: usize = 1_024;
            const ORBIT_TABLE_LEN: usize = 32;

            #[derive(Clone, Copy)]
            struct EdgeStepCache<'a> {
                len_m: f32,
                speed_mps: f32,
                detour_next: u32,
                neighbors: &'a [u32],
            }

            let n = self.edges.len();
            let hour_usize = usize::from(hour);
            let mut cache: Vec<EdgeStepCache<'_>> = Vec::with_capacity(n);
            let mut any_detour = false;
            for (i, e) in self.edges.iter().enumerate() {
                let raw_len = graph.edge_length_m(i as u32);
                let len_m = if raw_len.is_finite() && raw_len > 0.0 {
                    raw_len
                } else {
                    0.0
                };
                let needs_detour = e.congestion > 0.35 || e.hazard_at(hour) > 0.15;
                any_detour |= needs_detour;
                cache.push(EdgeStepCache {
                    len_m,
                    speed_mps: e.current_speed_mps(),
                    detour_next: if needs_detour { 0 } else { u32::MAX },
                    neighbors: graph.edge_neighbors(i as u32),
                });
            }
            if any_detour {
                for cur in 0..n {
                    if cache[cur].detour_next == u32::MAX {
                        continue;
                    }
                    let neighbors = cache[cur].neighbors;
                    if neighbors.is_empty() {
                        cache[cur].detour_next = u32::MAX;
                        continue;
                    }
                    let mut best = cur;
                    let mut best_cost = f32::INFINITY;
                    for &cand in neighbors {
                        let ci = cand as usize;
                        if ci >= n {
                            continue;
                        }
                        let cand_len = if cache[ci].len_m > 0.0 {
                            cache[ci].len_m
                        } else {
                            graph.edge_length_m(cand)
                        };
                        let cost =
                            cand_len / cache[ci].speed_mps + self.edges[ci].hazard_at(hour) * 40.0;
                        if cost < best_cost {
                            best_cost = cost;
                            best = ci;
                        }
                    }
                    cache[cur].detour_next = best as u32;
                }
            }

            let dt_f64 = f64::from(dt_seconds);
            let mut seen: [(u32, f64, usize); ORBIT_TABLE_LEN] =
                [(u32::MAX, 0.0, 0); ORBIT_TABLE_LEN];

            for d in &mut self.drivers {
                if !d.edge_progress_m.is_finite() || d.edge_progress_m < 0.0 {
                    d.edge_progress_m = 0.0;
                }
                let start_edge = d.edge as usize;
                if start_edge >= n {
                    continue;
                }
                let start_had_zero = self.edges[start_edge].vehicles == 0;
                let urgency = d.urgency_speed_scale();
                let resident_usize = d.resident as usize;
                let mut moved = false;
                let mut remaining_s = dt_f64;
                let mut hops = 0usize;
                let mut seen_len = 0usize;

                while remaining_s > 0.0 && hops < MAX_HOPS_PER_STEP {
                    let cur = d.edge as usize;
                    let Some(&ec) = cache.get(cur) else {
                        break;
                    };
                    if ec.neighbors.is_empty() || ec.len_m <= 0.0 {
                        break;
                    }

                    // Collapse deterministic ρ-orbits only at exact edge entry (`progress == 0.0`).
                    if d.edge_progress_m == 0.0 {
                        let cur_u32 = cur as u32;
                        let mut found = None;
                        for &(seen_edge, prev_rem, prev_hops) in &seen[..seen_len] {
                            if seen_edge == cur_u32 {
                                found = Some((prev_rem, prev_hops));
                                break;
                            }
                        }
                        if let Some((prev_rem, prev_hops)) = found {
                            let cycle_hops = hops - prev_hops;
                            let cycle_time = prev_rem - remaining_s;
                            if cycle_hops > 0 && cycle_time.is_finite() && cycle_time > 1e-12 {
                                let max_cycles_by_time = (remaining_s / cycle_time).floor();
                                let max_cycles_by_hops = (MAX_HOPS_PER_STEP - hops) / cycle_hops;
                                let full_cycles = max_cycles_by_time
                                    .max(0.0)
                                    .min(max_cycles_by_hops as f64)
                                    as usize;
                                if full_cycles > 0 {
                                    hops += full_cycles * cycle_hops;
                                    remaining_s =
                                        (remaining_s - (full_cycles as f64) * cycle_time).max(0.0);
                                    seen_len = 0;
                                    if hops >= MAX_HOPS_PER_STEP || remaining_s <= 0.0 {
                                        break;
                                    }
                                }
                            }
                        } else if seen_len < ORBIT_TABLE_LEN {
                            seen[seen_len] = (cur_u32, remaining_s, hops);
                            seen_len += 1;
                        }
                    }

                    let speed = f64::from((ec.speed_mps * urgency).max(0.1));
                    let edge_len = f64::from(ec.len_m);
                    let progress = f64::from(d.edge_progress_m);
                    let dist_left = (edge_len - progress).max(0.0);
                    let to_exit_s = dist_left / speed;
                    if remaining_s < to_exit_s {
                        d.edge_progress_m = (progress + speed * remaining_s) as f32;
                        break;
                    }
                    remaining_s -= to_exit_s;

                    let next = if ec.detour_next != u32::MAX {
                        ec.detour_next as usize
                    } else {
                        let pick = resident_usize
                            .wrapping_add(cur)
                            .wrapping_add(hour_usize)
                            % ec.neighbors.len();
                        let cand = ec.neighbors[pick] as usize;
                        if cand < n { cand } else { cur }
                    };
                    if next != cur {
                        d.edge = next as u32;
                        d.edge_progress_m = 0.0;
                        moved = true;
                    } else {
                        d.edge_progress_m = ec.len_m;
                        break;
                    }
                    hops += 1;
                }

                if moved {
                    let end_edge = d.edge as usize;
                    if end_edge != start_edge {
                        self.edges[start_edge].vehicles =
                            self.edges[start_edge].vehicles.saturating_sub(1);
                        self.edges[end_edge].vehicles =
                            self.edges[end_edge].vehicles.saturating_add(1);
                    } else if start_had_zero {
                        self.edges[start_edge].vehicles =
                            self.edges[start_edge].vehicles.saturating_add(1);
                    }
                }
            }
        }
        for e in &mut self.edges {
            e.recompute();
        }
    }

    /// Promotes up to `cap` drivers **strictly nearest by BFS graph hop distance**
    /// from `bridge.focus_edge()` over `graph.edge_neighbors`.
    pub fn promote_nearest(&self, graph: &impl RoadGraph, bridge: &mut dyn BodyBridge, cap: usize) -> usize {
        if cap == 0 || self.edges.is_empty() || self.drivers.is_empty() {
            return 0;
        }
        let Some(focus) = bridge.focus_edge() else {
            return 0;
        };
        let n = self.edges.len();
        if (focus as usize) >= n {
            return 0;
        }
        let mut dist = vec![u8::MAX; n];
        let mut touched = Vec::new();
        let mut edge_counts = vec![0usize; n];
        let mut queue = VecDeque::new();
        let mut buckets: [Vec<(u32, usize)>; 7] = std::array::from_fn(|_| Vec::new());
        let mut out = Vec::with_capacity(cap.min(self.drivers.len()));
        promote_nearest_bucketed(
            self,
            graph,
            focus,
            cap,
            &mut dist,
            &mut touched,
            &mut edge_counts,
            &mut queue,
            &mut buckets,
            &mut out,
        );
        for &idx in &out {
            let d = &self.drivers[idx];
            let speed = self.edges[d.edge as usize].current_speed_mps() * d.urgency_speed_scale();
            let alert = (d.risk_score() * 255.0).round() as u8;
            bridge.on_promote_driver(d.resident, d.edge, speed, alert);
        }
        out.len()
    }
}

#[inline]
fn sanitized_edge_len(graph: &impl RoadGraph, edge: u32) -> f32 {
    let raw = graph.edge_length_m(edge);
    if raw.is_finite() && raw > 0.0 {
        raw
    } else {
        100.0
    }
}

/// Cools the target edge's circadian `bad_hours` trauma/hazard memory when an
/// [`DispatchKind::Ems`] unit arrives on scene.
pub fn resolve_ems_trauma(traffic: &mut MacroTraffic, edge: u32, hour: u8) {
    let Some(e) = traffic.edges.get_mut(edge as usize) else {
        return;
    };
    let bin = ((hour % 24) / 3) as usize;
    let cur = e.bad_hours[bin];
    if cur > 0 {
        let cool = (cur / 2).max(16);
        e.bad_hours[bin] = cur.saturating_sub(cool);
    } else {
        let prev_bin = (bin + 7) % 8;
        let prev = e.bad_hours[prev_bin];
        if prev > 0 {
            let cool = (prev / 2).max(16);
            e.bad_hours[prev_bin] = prev.saturating_sub(cool);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn promote_nearest_bucketed(
    traffic: &MacroTraffic,
    graph: &impl RoadGraph,
    focus_edge: u32,
    cap: usize,
    dist: &mut Vec<u8>,
    touched: &mut Vec<u32>,
    edge_counts: &mut Vec<usize>,
    queue: &mut VecDeque<u32>,
    buckets: &mut [Vec<(u32, usize)>; 7],
    out: &mut Vec<usize>,
) {
    out.clear();
    let n = traffic.edges.len();
    if cap == 0 || n == 0 || traffic.drivers.is_empty() || (focus_edge as usize) >= n {
        return;
    }
    if dist.len() < n {
        dist.resize(n, u8::MAX);
    }
    if edge_counts.len() < n {
        edge_counts.resize(n, 0);
    }
    edge_counts[..n].fill(0);
    for d in &traffic.drivers {
        let ei = d.edge as usize;
        if ei < n {
            edge_counts[ei] += 1;
        }
    }

    queue.clear();
    touched.clear();
    let focus_idx = focus_edge as usize;
    dist[focus_idx] = 0;
    touched.push(focus_edge);
    queue.push_back(focus_edge);
    let mut covered = edge_counts[focus_idx];
    let mut max_hop = 0_u8;

    for hop in 0_u8..6_u8 {
        if covered >= cap {
            break;
        }
        let shell_len = queue.len();
        if shell_len == 0 {
            break;
        }
        let next_hop = hop + 1;
        let mut pushed_any = false;
        for _ in 0..shell_len {
            let Some(u) = queue.pop_front() else {
                break;
            };
            for &v in graph.edge_neighbors(u) {
                let vi = v as usize;
                if vi < n && dist[vi] == u8::MAX {
                    dist[vi] = next_hop;
                    touched.push(v);
                    covered = covered.saturating_add(edge_counts[vi]);
                    queue.push_back(v);
                    pushed_any = true;
                }
            }
        }
        if pushed_any {
            max_hop = next_hop;
        } else {
            break;
        }
    }

    for bucket in buckets.iter_mut() {
        bucket.clear();
    }
    for (idx, d) in traffic.drivers.iter().enumerate() {
        let ei = d.edge as usize;
        if ei < n {
            let hop = dist[ei];
            if hop <= max_hop {
                buckets[usize::from(hop)].push((d.resident, idx));
            }
        }
    }

    let max_hop_usize = usize::from(max_hop);
    for bucket in &mut buckets[..=max_hop_usize] {
        let remaining = cap - out.len();
        if remaining == 0 {
            break;
        }
        if bucket.len() <= remaining {
            bucket.sort_unstable();
            out.extend(bucket.iter().map(|&(_, idx)| idx));
        } else {
            let (prefix, _, _) = bucket.select_nth_unstable(remaining);
            prefix.sort_unstable();
            out.extend(prefix.iter().map(|&(_, idx)| idx));
            break;
        }
    }

    for &e in touched.iter() {
        dist[e as usize] = u8::MAX;
    }
    touched.clear();
    queue.clear();
}

#[derive(Clone, Copy, Debug)]
struct HeapNode {
    cost_s: f32,
    edge: u32,
}

impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost_s
            .total_cmp(&self.cost_s)
            .then_with(|| other.edge.cmp(&self.edge))
    }
}

impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapNode {}

/// Reusable multi-hop Dijkstra router, congestion-routed incident dispatcher,
/// and hop-bucketed nearest-driver promoter for [`MacroTraffic`].
///
/// Keeps all working scratch buffers internally so steady-state routing and
/// promotion queries perform zero heap allocations while adding zero bytes to
/// [`MacroTraffic`] or [`super::SocietyState`].
#[derive(Clone, Debug, Default)]
pub struct TrafficRouter {
    dist_s: Vec<f32>,
    prev: Vec<u32>,
    visited: Vec<u32>,
    visit_epoch: u32,
    heap: BinaryHeap<HeapNode>,
    next_hop_cache: HashMap<(u32, u32), u32>,
    route_scratch: Vec<u32>,
    promote_dist: Vec<u8>,
    promote_touched: Vec<u32>,
    promote_edge_counts: Vec<usize>,
    promote_queue: VecDeque<u32>,
    promote_buckets: [Vec<(u32, usize)>; 7],
}

impl TrafficRouter {
    /// Creates an empty router whose scratch buffers grow lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs epoch-stamped Dijkstra over `edges` from `start` to `goal` (`start != goal`).
    /// Returns `true` if `goal` was reached and populates `self.prev` for the current epoch.
    fn run_dijkstra_edges(
        &mut self,
        graph: &impl RoadGraph,
        edges: &[EdgeFlow],
        start: u32,
        goal: u32,
        hour: u8,
    ) -> bool {
        const BLOCKED_EDGE_PENALTY_S: f32 = 3_600.0;
        let n = edges.len();
        if n == 0 || (start as usize) >= n || (goal as usize) >= n {
            return false;
        }
        if self.visited.len() < n {
            self.dist_s.resize(n, f32::INFINITY);
            self.prev.resize(n, u32::MAX);
            self.visited.resize(n, 0);
        }
        self.visit_epoch = self.visit_epoch.wrapping_add(1);
        if self.visit_epoch == 0 {
            self.visited.fill(0);
            self.visit_epoch = 1;
        }
        let epoch = self.visit_epoch;
        self.heap.clear();

        let s = start as usize;
        self.visited[s] = epoch;
        self.dist_s[s] = 0.0;
        self.prev[s] = u32::MAX;
        self.heap.push(HeapNode { cost_s: 0.0, edge: start });

        while let Some(HeapNode { cost_s, edge: u }) = self.heap.pop() {
            let ui = u as usize;
            if cost_s > self.dist_s[ui] {
                continue;
            }
            if u == goal {
                return true;
            }
            for &v in graph.edge_neighbors(u) {
                let vi = v as usize;
                if vi >= n {
                    continue;
                }
                let ef = &edges[vi];
                let travel_s = sanitized_edge_len(graph, v) / ef.current_speed_mps();
                let hazard_s = ef.hazard_at(hour) * 40.0;
                let block_s = if v != goal && ef.blocked_vehicles > 0 {
                    BLOCKED_EDGE_PENALTY_S
                } else {
                    0.0
                };
                let cand_cost = cost_s + travel_s + hazard_s + block_s;
                if !cand_cost.is_finite() {
                    continue;
                }
                let is_better = if self.visited[vi] != epoch {
                    true
                } else {
                    cand_cost < self.dist_s[vi]
                };
                if is_better {
                    self.visited[vi] = epoch;
                    self.dist_s[vi] = cand_cost;
                    self.prev[vi] = u;
                    self.heap.push(HeapNode { cost_s: cand_cost, edge: v });
                }
            }
        }
        false
    }

    fn cached_next_hop(
        &mut self,
        graph: &impl RoadGraph,
        edges: &[EdgeFlow],
        start: u32,
        goal: u32,
        hour: u8,
    ) -> Option<u32> {
        if start == goal {
            return ((start as usize) < edges.len()).then_some(start);
        }
        if let Some(&cached) = self.next_hop_cache.get(&(start, goal)) {
            return (cached != u32::MAX).then_some(cached);
        }
        if !self.run_dijkstra_edges(graph, edges, start, goal, hour) {
            self.next_hop_cache.insert((start, goal), u32::MAX);
            return None;
        }
        let n = edges.len();
        let mut child = goal;
        let mut steps = 0usize;
        let mut first_hop = None;
        while steps < n {
            let parent = self.prev[child as usize];
            if parent == u32::MAX {
                break;
            }
            self.next_hop_cache.entry((parent, goal)).or_insert(child);
            if parent == start {
                first_hop = Some(child);
                break;
            }
            child = parent;
            steps += 1;
        }
        if first_hop.is_none() {
            self.next_hop_cache.insert((start, goal), u32::MAX);
        }
        first_hop
    }

    /// Computes the lowest-cost multi-hop route from `start` to `goal` over
    /// `graph` using live edge speeds, circadian `bad_hours` hazards, and a
    /// steep penalty against `blocked_vehicles > 0` (with finite emergency
    /// fallback if all corridors are blocked).
    ///
    /// Fills `out_path` from `start` to `goal` (inclusive) and returns the
    /// total estimated physical travel seconds across the traversed edges.
    /// Returns `None` (clearing `out_path`) if `start` or `goal` is out of
    /// bounds or unreachable.
    pub fn route_shortest_path(
        &mut self,
        graph: &impl RoadGraph,
        traffic: &MacroTraffic,
        start: u32,
        goal: u32,
        hour: u8,
        out_path: &mut Vec<u32>,
    ) -> Option<f32> {
        out_path.clear();
        let n = traffic.edges.len();
        if n == 0 || (start as usize) >= n || (goal as usize) >= n {
            return None;
        }
        if start == goal {
            out_path.push(start);
            return Some(0.0);
        }
        if !self.run_dijkstra_edges(graph, &traffic.edges, start, goal, hour) {
            return None;
        }
        let mut cur = goal;
        let mut steps = 0usize;
        while cur != u32::MAX && steps <= n {
            out_path.push(cur);
            if cur == start {
                break;
            }
            cur = self.prev[cur as usize];
            steps += 1;
        }
        if out_path.last().copied() != Some(start) {
            out_path.clear();
            return None;
        }
        out_path.reverse();

        let mut total_travel_s = 0.0_f64;
        for &e in &out_path[1..] {
            let ef = &traffic.edges[e as usize];
            total_travel_s +=
                f64::from(sanitized_edge_len(graph, e)) / f64::from(ef.current_speed_mps());
        }
        Some(total_travel_s as f32)
    }

    /// Returns the immediate next edge on the lowest-cost multi-hop route from
    /// `start` to `goal` (`Some(start)` when `start == goal` and in bounds, or
    /// `None` if out of bounds or unreachable).
    pub fn next_hop_to(
        &mut self,
        graph: &impl RoadGraph,
        traffic: &MacroTraffic,
        start: u32,
        goal: u32,
        hour: u8,
    ) -> Option<u32> {
        let n = traffic.edges.len();
        if n == 0 || (start as usize) >= n || (goal as usize) >= n {
            return None;
        }
        if start == goal {
            return Some(start);
        }
        if !self.run_dijkstra_edges(graph, &traffic.edges, start, goal, hour) {
            return None;
        }
        let mut child = goal;
        let mut steps = 0usize;
        while steps < n {
            let parent = self.prev[child as usize];
            if parent == start {
                return Some(child);
            }
            if parent == u32::MAX {
                return None;
            }
            child = parent;
            steps += 1;
        }
        None
    }

    /// Advances dispatches (with EMS trauma cooling), decays `bad_hours`, and
    /// routes resident drivers along multi-hop shortest paths toward
    /// `dest_place % edge_count`, reversing commutes on arrival and recording
    /// `late_shift_events` when delayed by congestion or hazards.
    pub fn step_edges_routed(
        &mut self,
        traffic: &mut MacroTraffic,
        graph: &impl RoadGraph,
        hour: u8,
        dt_seconds: u32,
        ledger: &mut SupplyLedger,
    ) {
        if traffic.edges.is_empty() {
            return;
        }

        // 1. Tick & resolve completed emergency / freight dispatches.
        let mut i = 0;
        while i < traffic.dispatches.len() {
            let d = &mut traffic.dispatches[i];
            d.eta_seconds = d.eta_seconds.saturating_sub(dt_seconds);
            if d.eta_seconds == 0 {
                let done = traffic.dispatches.swap_remove(i);
                traffic.resolved_dispatches = traffic.resolved_dispatches.saturating_add(1);
                if let Some(e) = traffic.edges.get_mut(done.target_edge as usize) {
                    e.blocked_vehicles = e.blocked_vehicles.saturating_sub(done.clears_blockage);
                }
                if done.kind == DispatchKind::Ems {
                    resolve_ems_trauma(traffic, done.target_edge, hour);
                }
                if done.clears_deficit > 0 {
                    let cleared = done.clears_deficit.min(ledger.delayed_units);
                    ledger.delayed_units -= cleared;
                    ledger.depot_stock_units = ledger.depot_stock_units.saturating_add(cleared);
                }
            } else {
                i += 1;
            }
        }

        // 2. Decay circadian bad-hour memory (~2 units/hour), accumulating sub-1800s remainders.
        let total_s = u64::from(traffic.decay_remainder_s).saturating_add(u64::from(dt_seconds));
        let decay = (total_s / 1_800).min(255) as u8;
        traffic.decay_remainder_s = (total_s % 1_800) as u32;
        if decay > 0 {
            for e in &mut traffic.edges {
                e.decay_bad_hours(decay);
            }
        }

        // 3. Recompute edge speeds before routing drivers.
        for e in &mut traffic.edges {
            e.recompute();
        }

        // 4. Advance drivers along multi-hop cached shortest paths toward `dest_place % edge_count`.
        if dt_seconds > 0 && !traffic.drivers.is_empty() {
            const MAX_HOPS_PER_STEP: usize = 1_024;
            let n = traffic.edges.len();
            self.next_hop_cache.clear();

            let MacroTraffic {
                edges,
                drivers,
                late_shift_events,
                ..
            } = traffic;

            let dt_f64 = f64::from(dt_seconds);
            for d in drivers.iter_mut() {
                if !d.edge_progress_m.is_finite() || d.edge_progress_m < 0.0 {
                    d.edge_progress_m = 0.0;
                }
                let start_edge = d.edge as usize;
                if start_edge >= n {
                    continue;
                }
                let mut goal = (d.dest_place as usize % n) as u32;
                if d.edge == goal {
                    std::mem::swap(&mut d.origin_place, &mut d.dest_place);
                    goal = (d.dest_place as usize % n) as u32;
                    if d.edge == goal {
                        continue;
                    }
                }

                let start_had_zero = edges[start_edge].vehicles == 0;
                let urgency = d.urgency_speed_scale();
                let mut moved = false;
                let mut delayed = false;
                let mut remaining_s = dt_f64;
                let mut hops = 0usize;

                while remaining_s > 0.0 && hops < MAX_HOPS_PER_STEP {
                    let cur = d.edge as usize;
                    if cur >= n {
                        break;
                    }
                    let ef = &edges[cur];
                    if ef.congestion > 0.35 || ef.hazard_at(hour) > 0.15 || ef.blocked_vehicles > 0
                    {
                        delayed = true;
                    }
                    let raw_len = graph.edge_length_m(cur as u32);
                    if !raw_len.is_finite() || raw_len <= 0.0 {
                        break;
                    }
                    let speed = f64::from((ef.current_speed_mps() * urgency).max(0.1));
                    let edge_len = f64::from(raw_len);
                    let progress = f64::from(d.edge_progress_m);
                    let dist_left = (edge_len - progress).max(0.0);
                    let to_exit_s = dist_left / speed;
                    if remaining_s < to_exit_s {
                        d.edge_progress_m = (progress + speed * remaining_s) as f32;
                        break;
                    }
                    remaining_s -= to_exit_s;

                    let Some(next) = self.cached_next_hop(graph, edges, cur as u32, goal, hour)
                    else {
                        d.edge_progress_m = raw_len;
                        break;
                    };
                    if next == cur as u32 || (next as usize) >= n {
                        d.edge_progress_m = raw_len;
                        break;
                    }
                    d.edge = next;
                    d.edge_progress_m = 0.0;
                    moved = true;
                    hops += 1;

                    let entered = &edges[next as usize];
                    if entered.congestion > 0.35
                        || entered.hazard_at(hour) > 0.15
                        || entered.blocked_vehicles > 0
                    {
                        delayed = true;
                    }

                    if d.edge == goal {
                        std::mem::swap(&mut d.origin_place, &mut d.dest_place);
                        goal = (d.dest_place as usize % n) as u32;
                        if d.edge == goal {
                            break;
                        }
                    }
                }

                if moved {
                    let end_edge = d.edge as usize;
                    if end_edge != start_edge {
                        edges[start_edge].vehicles = edges[start_edge].vehicles.saturating_sub(1);
                        edges[end_edge].vehicles = edges[end_edge].vehicles.saturating_add(1);
                    } else if start_had_zero {
                        edges[start_edge].vehicles = edges[start_edge].vehicles.saturating_add(1);
                    }
                }
                if delayed {
                    *late_shift_events = late_shift_events.saturating_add(1);
                }
            }
        }

        for e in &mut traffic.edges {
            e.recompute();
        }
    }

    /// Applies `incident` via [`MacroTraffic::apply_incident`] and updates the
    /// newly spawned [`DispatchOrder`] ETAs using live graph travel time from
    /// `station_edge` to the incident edge across congested corridors.
    ///
    /// Returns `None` if the incident target edge is out of bounds, or
    /// `Some((incident_id, routed_travel_s))` where `routed_travel_s` is `None`
    /// if `station_edge` is out of bounds or unreachable from the incident edge
    /// (leaving default ETAs intact).
    pub fn dispatch_incident_routed(
        &mut self,
        traffic: &mut MacroTraffic,
        graph: &impl RoadGraph,
        incident: HostIncident,
        hour: u8,
        station_edge: u32,
        bridge: Option<&mut dyn BodyBridge>,
    ) -> Option<(u32, Option<u32>)> {
        let target_edge = match incident {
            HostIncident::Crash { edge, .. }
            | HostIncident::RoadBlock { edge, .. }
            | HostIncident::Fire { edge, .. }
            | HostIncident::SupplyShortage { depot_edge: edge, .. } => edge,
        };
        let before_len = traffic.dispatches.len();
        let (inc_id, _) = traffic.apply_incident(incident, hour, bridge)?;

        let mut path = std::mem::take(&mut self.route_scratch);
        let routed =
            self.route_shortest_path(graph, traffic, station_edge, target_edge, hour, &mut path);
        if routed.is_none() {
            self.route_scratch = path;
            return Some((inc_id, None));
        }

        let approach_s: f64 = if path.len() <= 1 {
            0.0
        } else {
            let mut sum = 0.0_f64;
            for &e in &path[..path.len() - 1] {
                let ef = &traffic.edges[e as usize];
                sum +=
                    f64::from(sanitized_edge_len(graph, e)) / f64::from(ef.current_speed_mps());
            }
            let target_ef = &traffic.edges[target_edge as usize];
            let target_speed = if target_ef.blocked_vehicles > 0 {
                if target_ef.free_speed_mps.is_finite() && target_ef.free_speed_mps > 0.0 {
                    target_ef.free_speed_mps
                } else {
                    13.9
                }
            } else {
                target_ef.current_speed_mps()
            };
            sum += 0.5 * f64::from(sanitized_edge_len(graph, target_edge))
                / f64::from(target_speed);
            sum
        };
        self.route_scratch = path;

        for order in &mut traffic.dispatches[before_len..] {
            let (scale, prep_s): (f64, f64) = match order.kind {
                DispatchKind::FireDept | DispatchKind::Police => (0.85, 15.0),
                DispatchKind::Ems => (0.95, 20.0),
                DispatchKind::Tow => (1.35, 30.0),
                DispatchKind::Freight => (1.50, 40.0),
            };
            let eta = (approach_s * scale + prep_s)
                .round()
                .clamp(1.0, f64::from(u32::MAX)) as u32;
            order.eta_seconds = eta;
        }

        let routed_travel_s = if approach_s.is_finite() && approach_s > 0.0 {
            approach_s.round().clamp(1.0, f64::from(u32::MAX)) as u32
        } else {
            0
        };
        Some((inc_id, Some(routed_travel_s)))
    }

    /// Cools the target edge's circadian `bad_hours` trauma/hazard counter on
    /// EMS arrival (delegates to [`resolve_ems_trauma`]).
    pub fn resolve_ems_trauma(traffic: &mut MacroTraffic, edge: u32, hour: u8) {
        resolve_ems_trauma(traffic, edge, hour);
    }

    /// Zero-steady-state-allocation hop-bucketed (`0..=6`) nearest-driver
    /// promotion matching [`MacroTraffic::promote_nearest`]'s exact
    /// `(hop, resident, idx)` ordering.
    pub fn promote_nearest_with_scratch(
        &mut self,
        traffic: &MacroTraffic,
        graph: &impl RoadGraph,
        focus_edge: u32,
        cap: usize,
        out: &mut Vec<usize>,
    ) {
        promote_nearest_bucketed(
            traffic,
            graph,
            focus_edge,
            cap,
            &mut self.promote_dist,
            &mut self.promote_touched,
            &mut self.promote_edge_counts,
            &mut self.promote_queue,
            &mut self.promote_buckets,
            out,
        );
    }
}

#[cfg(test)]
mod wave4_tests {
    use super::super::host::{SimpleEdge, SimpleRoadGraph};
    use super::*;

    #[derive(Debug, Default)]
    struct CollectBridge {
        focus: Option<u32>,
        promoted: Vec<(u32, u32)>,
        dispatched: Vec<(DispatchKind, u32, u32)>,
    }

    impl BodyBridge for CollectBridge {
        fn focus_edge(&self) -> Option<u32> {
            self.focus
        }

        fn on_promote_driver(&mut self, resident: u32, edge: u32, _speed_mps: f32, _alert: u8) {
            self.promoted.push((resident, edge));
        }

        fn on_dispatch(&mut self, kind: DispatchKind, target_edge: u32, incident_id: u32) {
            self.dispatched.push((kind, target_edge, incident_id));
        }
    }

    #[test]
    fn multihop_router_bypass_routed_dispatch_and_hop_bucket_parity() {
        // 1. Two-corridor ladder (direct 0->1->2->6 vs bypass 0->3->4->5->6) + isolated edge 7.
        let ladder = SimpleRoadGraph::new(vec![
            SimpleEdge { length_m: 100.0, free_speed_mps: 15.0, capacity: 20, town: 0, neighbors: vec![1, 3] },
            SimpleEdge { length_m: 100.0, free_speed_mps: 15.0, capacity: 20, town: 0, neighbors: vec![0, 2] },
            SimpleEdge { length_m: 100.0, free_speed_mps: 15.0, capacity: 20, town: 0, neighbors: vec![1, 6] },
            SimpleEdge { length_m: 110.0, free_speed_mps: 14.0, capacity: 24, town: 0, neighbors: vec![0, 4] },
            SimpleEdge { length_m: 110.0, free_speed_mps: 14.0, capacity: 24, town: 1, neighbors: vec![3, 5] },
            SimpleEdge { length_m: 110.0, free_speed_mps: 14.0, capacity: 24, town: 1, neighbors: vec![4, 6] },
            SimpleEdge { length_m: 100.0, free_speed_mps: 15.0, capacity: 20, town: 1, neighbors: vec![2, 5] },
            SimpleEdge { length_m: 100.0, free_speed_mps: 15.0, capacity: 20, town: 1, neighbors: Vec::new() },
        ]);

        let mut traffic = MacroTraffic::from_graph(&ladder);
        let mut ledger = SupplyLedger::new(100_000, 50_000, 80_000, 300);
        let mut router = TrafficRouter::new();
        let mut path = Vec::new();

        let clear_s = router
            .route_shortest_path(&ladder, &traffic, 0, 6, 8, &mut path)
            .expect("clear route exists");
        assert_eq!(path, vec![0, 1, 2, 6]);
        assert!((clear_s - 20.0).abs() < 1e-2);
        assert_eq!(router.next_hop_to(&ladder, &traffic, 0, 6, 8), Some(1));
        assert_eq!(router.route_shortest_path(&ladder, &traffic, 0, 0, 8, &mut path), Some(0.0));
        assert_eq!(path, vec![0]);
        assert!(router.route_shortest_path(&ladder, &traffic, 0, 7, 8, &mut path).is_none());
        assert!(path.is_empty());
        assert_eq!(router.next_hop_to(&ladder, &traffic, 0, 7, 8), None);

        // Fire blocks edge 2 while hop-1 edge 1 stays clear; router must take the 3-hop bypass.
        traffic
            .apply_incident(HostIncident::Fire { edge: 2, severity_u8: 3 }, 8, None)
            .expect("valid fire edge");
        assert_eq!(traffic.edges[1].blocked_vehicles, 0);
        assert!(traffic.edges[2].blocked_vehicles > 0);

        let bypass_s = router
            .route_shortest_path(&ladder, &traffic, 0, 6, 8, &mut path)
            .expect("bypass route exists");
        assert_eq!(path, vec![0, 3, 4, 5, 6]);
        assert!(bypass_s > clear_s);
        assert_eq!(router.next_hop_to(&ladder, &traffic, 0, 6, 8), Some(3));

        for r in 1..=4u32 {
            assert!(traffic.add_driver(DriverState::from_resident(
                r, 0, 0, 6, 0.0, 0.0, false, false,
            )));
        }
        router.step_edges_routed(&mut traffic, &ladder, 8, 10, &mut ledger);
        assert_eq!(traffic.edges[1].vehicles, 0);
        assert_eq!(traffic.edges[2].vehicles, 0);
        assert_eq!(traffic.edges[3].vehicles, 4);

        router.step_edges_routed(&mut traffic, &ladder, 8, 30, &mut ledger);
        assert_eq!(traffic.edges[1].vehicles, 0);
        assert_eq!(traffic.edges[2].vehicles, 0);
        assert!(traffic.drivers.iter().all(|d| d.origin_place == 6 && d.dest_place == 0));
        assert_eq!(traffic.edges.iter().map(|e| e.vehicles).sum::<u32>(), 4);
        assert_eq!(ledger.delta_cents(), 0);

        // 2. Congestion-routed incident dispatch & EMS trauma cooling.
        let corridor = SimpleRoadGraph::new(vec![
            SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![1] },
            SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![0, 2] },
            SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![1, 3] },
            SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![2, 4] },
            SimpleEdge { length_m: 150.0, free_speed_mps: 15.0, capacity: 8, town: 0, neighbors: vec![3] },
        ]);
        let hour = 8u8;
        let bin = ((hour % 24) / 3) as usize;

        let mut clear_corr = MacroTraffic::from_graph(&corridor);
        let mut bridge = CollectBridge::default();
        let (inc_clear, clear_routed) = router
            .dispatch_incident_routed(
                &mut clear_corr,
                &corridor,
                HostIncident::Crash { edge: 4, driver: 1, severity_u8: 3 },
                hour,
                0,
                Some(&mut bridge),
            )
            .expect("valid crash edge");
        assert_eq!(inc_clear, 1);
        assert!(clear_routed.is_some_and(|s| s > 0));
        assert_eq!(bridge.dispatched.len(), 3);
        let ems_clear = clear_corr
            .dispatches
            .iter()
            .find(|d| d.kind == DispatchKind::Ems)
            .expect("EMS dispatch")
            .eta_seconds;

        let mut busy_corr = MacroTraffic::from_graph(&corridor);
        let mut next_res = 1u32;
        for edge in 1..=3u32 {
            for _ in 0..24 {
                assert!(busy_corr.add_driver(DriverState::from_resident(
                    next_res, edge, 0, 4, 0.0, 0.0, false, false,
                )));
                next_res += 1;
            }
        }
        let (_, busy_routed) = router
            .dispatch_incident_routed(
                &mut busy_corr,
                &corridor,
                HostIncident::Crash { edge: 4, driver: 1, severity_u8: 3 },
                hour,
                0,
                None,
            )
            .expect("valid crash edge");
        assert!(busy_routed.is_some_and(|s| s > clear_routed.unwrap()));
        let ems_busy = busy_corr
            .dispatches
            .iter()
            .find(|d| d.kind == DispatchKind::Ems)
            .expect("EMS dispatch")
            .eta_seconds;
        assert!(ems_busy >= ems_clear * 2);

        // OOB incident returns None; unreachable station leaves default ETAs intact.
        assert!(
            router
                .dispatch_incident_routed(
                    &mut busy_corr,
                    &corridor,
                    HostIncident::RoadBlock { edge: 99, severity_u8: 1 },
                    hour,
                    0,
                    None,
                )
                .is_none()
        );
        let (_, unreach_routed) = router
            .dispatch_incident_routed(
                &mut traffic,
                &ladder,
                HostIncident::RoadBlock { edge: 6, severity_u8: 1 },
                hour,
                7,
                None,
            )
            .expect("valid edge");
        assert_eq!(unreach_routed, None);

        // EMS arrival cools bad_hours inside step_edges_routed (< 1800s isolates from decay),
        // and direct resolve_ems_trauma cools further safely.
        let bad_before = clear_corr.edges[4].bad_hours[bin];
        assert_eq!(bad_before, 72);
        assert!(ems_clear < 1_800);
        router.step_edges_routed(&mut clear_corr, &corridor, hour, ems_clear, &mut ledger);
        let after_ems = clear_corr.edges[4].bad_hours[bin];
        assert!(after_ems < bad_before);
        resolve_ems_trauma(&mut clear_corr, 4, hour);
        assert!(clear_corr.edges[4].bad_hours[bin] < after_ems);
        TrafficRouter::resolve_ems_trauma(&mut clear_corr, 999, hour);
        assert_eq!(ledger.delta_cents(), 0);

        // 3. Hop-bucket promote_nearest_with_scratch matches MacroTraffic::promote_nearest exactly.
        let ring = SimpleRoadGraph::ring(12, 2);
        let mut ring_traffic = MacroTraffic::from_graph(&ring);
        for &(res, edge) in &[
            (30u32, 0u32),
            (10, 0),
            (20, 0),
            (15, 1),
            (5, 1),
            (25, 11),
            (1, 11),
            (99, 2),
            (4, 6),
        ] {
            assert!(ring_traffic.add_driver(DriverState::from_resident(
                res, edge, edge, (edge + 3) % 12, 0.0, 0.0, false, false,
            )));
        }

        let mut scratch_out = Vec::new();
        for focus in [0u32, 3, 6] {
            for cap in [0usize, 1, 3, 5, 12] {
                router.promote_nearest_with_scratch(
                    &ring_traffic,
                    &ring,
                    focus,
                    cap,
                    &mut scratch_out,
                );
                let mut ref_bridge = CollectBridge {
                    focus: Some(focus),
                    promoted: Vec::new(),
                    dispatched: Vec::new(),
                };
                let promoted = ring_traffic.promote_nearest(&ring, &mut ref_bridge, cap);
                assert_eq!(scratch_out.len(), promoted);
                let got: Vec<(u32, u32)> = scratch_out
                    .iter()
                    .map(|&idx| (ring_traffic.drivers[idx].resident, ring_traffic.drivers[idx].edge))
                    .collect();
                assert_eq!(got, ref_bridge.promoted);
            }
        }
        router.promote_nearest_with_scratch(&ring_traffic, &ring, 0, 5, &mut scratch_out);
        let top5: Vec<(u32, u32)> = scratch_out
            .iter()
            .map(|&idx| (ring_traffic.drivers[idx].resident, ring_traffic.drivers[idx].edge))
            .collect();
        assert_eq!(top5, vec![(10, 0), (20, 0), (30, 0), (1, 11), (5, 1)]);
    }
}
