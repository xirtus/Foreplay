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

use std::collections::VecDeque;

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
        if cap == 0 || self.edges.is_empty() {
            return 0;
        }
        let Some(focus) = bridge.focus_edge() else {
            return 0;
        };
        let n = self.edges.len();
        if (focus as usize) >= n {
            return 0;
        }
        // Bounded BFS up to 6 hops.
        let mut dist = vec![u8::MAX; n];
        let mut q = VecDeque::new();
        dist[focus as usize] = 0;
        q.push_back(focus);
        while let Some(u) = q.pop_front() {
            let du = dist[u as usize];
            if du >= 6 {
                continue;
            }
            for &v in graph.edge_neighbors(u) {
                let vi = v as usize;
                if vi < n && dist[vi] == u8::MAX {
                    dist[vi] = du + 1;
                    q.push_back(v);
                }
            }
        }
        let mut ranked: Vec<(u8, u32, usize)> = self
            .drivers
            .iter()
            .enumerate()
            .filter_map(|(idx, d)| {
                let di = *dist.get(d.edge as usize)?;
                (di != u8::MAX).then_some((di, d.resident, idx))
            })
            .collect();
        ranked.sort_unstable();
        let take = ranked.len().min(cap);
        for &(_, _, idx) in &ranked[..take] {
            let d = &self.drivers[idx];
            let speed = self.edges[d.edge as usize].current_speed_mps() * d.urgency_speed_scale();
            let alert = (d.risk_score() * 255.0).round() as u8;
            bridge.on_promote_driver(d.resident, d.edge, speed, alert);
        }
        take
    }
}
