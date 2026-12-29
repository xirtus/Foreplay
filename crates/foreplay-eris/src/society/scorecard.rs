// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Golden end-to-end Living Society scorecard & strict RFC-8259 JSON export.

/// Compact single-line verification receipt for an entire living-society run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SocietyScorecard {
    pub causal_chain_complete: bool,
    pub money_delta_cents: i128,
    pub active_memes: usize,
    pub bytes_per_person_added: usize,
    pub promoted_drivers: usize,
    pub dispatches: usize,
    pub resolved_dispatches: u32,
    pub late_shift_events: u32,
    pub supply_delay_events: u32,
    pub determinism_checksum: u64,
    pub step_us_p50: f64,
    pub step_us_p99: f64,
}

fn json_nonneg_f64(v: f64) -> String {
    if v.is_finite() && v >= 0.0 {
        format!("{v:.2}")
    } else {
        "null".to_string()
    }
}

impl SocietyScorecard {
    /// Whether every non-negotiable invariant holds.
    #[must_use]
    pub const fn pass(&self) -> bool {
        self.causal_chain_complete
            && self.money_delta_cents == 0
            && self.active_memes <= super::media::MAX_ACTIVE_MEMES
            && self.bytes_per_person_added == 0
            && self.step_us_p50.is_finite()
            && self.step_us_p99.is_finite()
            && self.step_us_p50 >= 0.0
            && self.step_us_p99 >= 0.0
    }

    /// Emits strict zero-dependency RFC-8259 JSON (`NaN`/inf/neg emit `null`).
    #[must_use]
    pub fn to_json(&self) -> String {
        format!(
            concat!(
                "{{",
                "\"pass\":{},",
                "\"causal_chain_complete\":{},",
                "\"money_delta_cents\":{},",
                "\"active_memes\":{},",
                "\"bytes_per_person_added\":{},",
                "\"promoted_drivers\":{},",
                "\"dispatches\":{},",
                "\"resolved_dispatches\":{},",
                "\"late_shift_events\":{},",
                "\"supply_delay_events\":{},",
                "\"determinism_checksum\":\"0x{:016x}\",",
                "\"step_us_p50\":{},",
                "\"step_us_p99\":{}",
                "}}"
            ),
            self.pass(),
            self.causal_chain_complete,
            self.money_delta_cents,
            self.active_memes,
            self.bytes_per_person_added,
            self.promoted_drivers,
            self.dispatches,
            self.resolved_dispatches,
            self.late_shift_events,
            self.supply_delay_events,
            self.determinism_checksum,
            json_nonneg_f64(self.step_us_p50),
            json_nonneg_f64(self.step_us_p99),
        )
    }
}
