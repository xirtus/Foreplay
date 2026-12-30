// SPDX-License-Identifier: GPL-3.0-only
//! Integration tests verifying live Eris counterfactual execution, Pareto policy comparison,
//! `CausalLedger` `Ctrl+Z` bit-exact rewind, and real measured `LivingWorldDock` scrub timings.

#![forbid(unsafe_code)]

use egui::{Pos2, Rect, Vec2};
use foreplay_editor::tabs::living_world_dock::{EpochScrubJump, HOURS_PER_DAY, LivingWorldDock};
use foreplay_editor::tabs::society_studio::{
    LEDGER_SLOT_FOOD_DELTA, LEDGER_SLOT_RENT_DELTA, LEDGER_SLOT_STIMULUS, LEDGER_SLOT_WAGE_DELTA,
    SocietyStudioTab,
};
use foreplay_player::foreplay_eris::society::HostIncident;

#[test]
fn society_studio_zero_sum_forecast_and_pareto_policy_batch() {
    let mut tab = SocietyStudioTab::with_metropolis(24, 750);
    tab.wage_delta_cents = 600;
    tab.rent_delta_cents = -300;
    tab.food_delta_units = 35;
    tab.stimulus_per_quarter_cents = 40_000;
    tab.forecast_days = 120;

    let diff = tab.run_forecast();
    assert!(
        diff.is_cash_conserved(),
        "counterfactual simulation must conserve cash strictly"
    );
    assert_eq!(diff.baseline_cash_drift, 0);
    assert_eq!(diff.fork_cash_drift, 0);
    assert_eq!(diff.baseline_day, 120);
    assert_eq!(diff.fork_day, 120);
    assert_eq!(
        diff.delta_households_cents + diff.delta_merchants_cents,
        0,
        "household and merchant cash deltas must cancel to zero"
    );

    let snap = tab.headless_snapshot();
    assert_eq!(snap.quarters, 24);
    assert_eq!(snap.pop_per_quarter, 750);
    assert_eq!(snap.total_population, 24 * 750);
    assert!(snap.cash_conserved);
    assert!(snap.last_forecast_ms.is_finite() && snap.last_forecast_ms >= 0.0);
    assert_eq!(snap.policy_count, 5);
    assert!(
        snap.pareto_optimal_count >= 1 && snap.pareto_optimal_count < snap.policy_count,
        "Pareto frontier must classify optimal and dominated policies"
    );
    for outcome in &snap.policy_outcomes {
        assert!(
            outcome.diff.is_cash_conserved(),
            "policy '{}' must conserve cash",
            outcome.name
        );
    }
    assert!(
        snap.last_sensitivity
            .expect("sensitivity gradient computed")
            .is_cash_conserved()
    );
}

#[test]
fn society_studio_causal_ledger_ctrl_z_bit_exact_rewind() {
    let mut tab = SocietyStudioTab::new();
    let checksum_0 = tab.edit_ledger().checksum();
    let wage_0 = tab.wage_delta_cents;
    let rent_0 = tab.rent_delta_cents;
    let food_0 = tab.food_delta_units;
    let stim_0 = tab.stimulus_per_quarter_cents;

    assert!(tab.apply_ledger_edit(101, LEDGER_SLOT_WAGE_DELTA, 1, 1_450));
    let checksum_1 = tab.edit_ledger().checksum();
    assert!(tab.apply_ledger_edit(102, LEDGER_SLOT_RENT_DELTA, 2, -620));
    let checksum_2 = tab.edit_ledger().checksum();
    assert!(tab.apply_ledger_edit(103, LEDGER_SLOT_FOOD_DELTA, 3, 90));
    let checksum_3 = tab.edit_ledger().checksum();
    assert!(tab.apply_ledger_edit(104, LEDGER_SLOT_STIMULUS, 4, 120_000));

    assert_eq!(tab.edit_ledger().tick(), 4);
    assert_eq!(tab.wage_delta_cents, 1_450);
    assert_eq!(tab.rent_delta_cents, -620);
    assert_eq!(tab.food_delta_units, 90);
    assert_eq!(tab.stimulus_per_quarter_cents, 120_000);

    assert_eq!(tab.undo_last_edit(), 1);
    assert_eq!(tab.edit_ledger().checksum(), checksum_3);
    assert_eq!(tab.stimulus_per_quarter_cents, stim_0);

    assert_eq!(tab.undo_last_edit(), 1);
    assert_eq!(tab.edit_ledger().checksum(), checksum_2);
    assert_eq!(tab.food_delta_units, food_0);

    assert_eq!(tab.undo_last_edit(), 1);
    assert_eq!(tab.edit_ledger().checksum(), checksum_1);
    assert_eq!(tab.rent_delta_cents, rent_0);

    assert_eq!(tab.undo_last_edit(), 1);
    assert_eq!(tab.edit_ledger().checksum(), checksum_0);
    assert_eq!(tab.wage_delta_cents, wage_0);
    assert_eq!(tab.edit_ledger().tick(), 0);
    assert_eq!(tab.undo_last_edit(), 0);
}

#[test]
fn living_world_dock_real_measured_scrub_timings_and_headless_ui() {
    let mut dock = LivingWorldDock::with_demo_world(0xCAFE_BABE_0005_1234);
    assert_eq!(dock.timeline.last_scrub_ms, 0.0);
    let initial_digest = dock.authoritative_digest();
    let initial_crystal_checksum = dock.society_timeline().checksum();

    let mut all_matched_static = true;
    let mut total_days = 0_u32;
    for jump in EpochScrubJump::ALL {
        dock.scrub_jump(jump);
        total_days = total_days.saturating_add((jump.hours() / HOURS_PER_DAY) as u32);
        assert!(dock.timeline.last_scrub_ms.is_finite() && dock.timeline.last_scrub_ms >= 0.0);
        assert_eq!(dock.society_cash_drift_cents(), 0);
        assert_eq!(
            dock.society_timeline()
                .city()
                .quarters
                .first()
                .map_or(0, |q| q.day),
            total_days
        );
        if dock.timeline.last_scrub_ms != jump.estimated_cost_ms() {
            all_matched_static = false;
        }
    }
    assert!(
        !all_matched_static,
        "LivingWorldDock must measure real Instant durations rather than returning static constants"
    );

    // Rewind every jump bit-for-bit.
    for _ in EpochScrubJump::ALL {
        assert!(dock.rewind_last_scrub());
        assert!(dock.timeline.last_scrub_ms.is_finite() && dock.timeline.last_scrub_ms >= 0.0);
    }
    assert_eq!(dock.society_checkpoint_count(), 1);
    assert_eq!(dock.authoritative_digest(), initial_digest);
    assert_eq!(dock.society_timeline().checksum(), initial_crystal_checksum);

    // Render both docks headlessly via egui to verify zero panics across both panels.
    let mut studio = SocietyStudioTab::new();
    let _ = studio.run_forecast();
    assert!(
        studio
            .inject_incident(HostIncident::Crash {
                edge: 0,
                driver: 2,
                severity_u8: 160,
            })
            .is_some()
    );
    studio.step_runtime_hours(1);

    let ctx = egui::Context::default();
    let raw_input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0))),
        ..Default::default()
    };
    let mut out = ctx.run_ui(raw_input, |ui| {
        studio.draw_ui(ui);
        ui.separator();
        dock.ui(ui);
    });
    assert!(!out.shapes.is_empty());
    out.textures_delta.clear();
}
