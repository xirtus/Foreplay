// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#![forbid(unsafe_code)]

//! Integration invariant tests for [`foreplay_eris::world_pulse`]:
//! - 365-day exact `i128` cash, food, and population conservation across arbitrary topologies.
//! - Monotonic congestion throttling of trade, migration, and cross-region media contagion.
//! - Closed-loop `RoadGraph` / `MacroTraffic` / `CitySocietyBridge` / `AcousticRing` unification.
//! - Strict RFC-8259 JSON export (zero `NaN`/`Inf`/`-0.0`) and `postcard` mid-run resume parity.
//! - Hostile inputs (0 quarters, OOB corridors, `NaN`/`±inf`/`-0.0`, `i64::MAX`/`u32::MAX`, corrupt bytes).

use std::collections::BTreeSet;

use foreplay_eris::living::city::City;
use foreplay_eris::society::{
    AcousticRing, CitySocietyBridge, HostIncident, MacroTraffic, MemeKind, OutletKind,
    PersonaTraits, SimpleRoadGraph, TimeCrystalCity, TimeCrystalQuarter,
};
use foreplay_eris::world_pulse::{
    BASE_FOOD_PRICE_CENTS, LeadKind, MAX_WORLD_LEADS, RegionCorridor, WorldPulse, WorldPulseReport,
};

struct JsonCheck<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCheck<'a> {
    fn verify(json: &'a str) -> Result<(), String> {
        let mut p = Self {
            bytes: json.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        p.value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing JSON bytes at {}", p.pos));
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn value(&mut self) -> Result<(), String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => self.string(),
            Some(b't') => self.lit(b"true"),
            Some(b'f') => self.lit(b"false"),
            Some(b'n') => self.lit(b"null"),
            Some(b'-' | b'0'..=b'9') => self.number(),
            other => Err(format!("unexpected byte {other:?} at {}", self.pos)),
        }
    }

    fn lit(&mut self, expected: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(format!("invalid literal at {}", self.pos))
        }
    }

    fn string(&mut self) -> Result<(), String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected '\"' at {}", self.pos));
        }
        self.pos += 1;
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'"' {
                return Ok(());
            }
            if b < 0x20 {
                return Err(format!("raw control byte 0x{b:02x}"));
            }
            if b == b'\\' {
                let esc = self.peek().ok_or_else(|| "eof in escape".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        for _ in 0..4 {
                            let h = self.peek().ok_or_else(|| "eof in \\u".to_string())?;
                            if !h.is_ascii_hexdigit() {
                                return Err("bad hex digit in \\u".to_string());
                            }
                            self.pos += 1;
                        }
                    }
                    _ => return Err(format!("bad escape 0x{esc:02x}")),
                }
            }
        }
        Err("unterminated string".to_string())
    }

    fn number(&mut self) -> Result<(), String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("bad number at {start}")),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("missing fraction digit at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!("missing exponent digit at {}", self.pos));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let raw = &self.bytes[start..self.pos];
        if raw.starts_with(b"-0") && raw[1..].iter().all(|&b| b == b'0' || b == b'.') {
            return Err(format!("negative zero emitted at {start}"));
        }
        Ok(())
    }

    fn array(&mut self) -> Result<(), String> {
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.value()?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn object(&mut self) -> Result<(), String> {
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            self.string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            self.value()?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

fn assert_rfc8259(json: &str) {
    assert!(!json.contains("NaN"), "NaN in JSON: {json}");
    assert!(!json.contains("Infinity"), "Infinity in JSON: {json}");
    // Exact negative-zero number rejection is enforced by `JsonCheck::number`
    // without false-positiving on negative floats like `-0.0170`.
    JsonCheck::verify(json).unwrap_or_else(|e| panic!("RFC-8259 violation ({e}): {json}"));
}

fn build_six_quarter_region() -> WorldPulse {
    let quarters = vec![
        // 0: Dense harbor metro (food deficit, rich merchants)
        TimeCrystalQuarter::new(0, 2_000, 300, 120, 240_000, 230_000, 10_000_000, 60_000_000),
        // 1: Relay market town
        TimeCrystalQuarter::new(1, 900, 1_500, 220, 110_000, 95_000, 6_000_000, 24_000_000),
        // 2: Granary valley (major food exporter)
        TimeCrystalQuarter::new(2, 600, 8_000, 850, 90_000, 50_000, 7_000_000, 22_000_000),
        // 3: Struggling mining town (low stock, high rent)
        TimeCrystalQuarter::new(3, 1_200, 50, 60, 85_000, 120_000, 4_500_000, 18_000_000),
        // 4: Prosperous university enclave
        TimeCrystalQuarter::new(4, 700, 4_000, 300, 125_000, 70_000, 9_500_000, 30_000_000),
        // 5: Disconnected island quarter (no corridors)
        TimeCrystalQuarter::new(5, 300, 800, 70, 36_000, 30_000, 2_000_000, 8_000_000),
    ];
    let corridors = vec![
        RegionCorridor::new(0, 1, 450, 60).with_road_edge(10, 180.0),
        RegionCorridor::new(1, 2, 500, 50).with_road_edge(11, 240.0),
        RegionCorridor::new(1, 3, 300, 75).with_road_edge(12, 320.0),
        RegionCorridor::new(3, 4, 240, 90).with_road_edge(13, 210.0),
        RegionCorridor::directed(2, 4, 350, 30).with_road_edge(14, 400.0),
    ];
    WorldPulse::new(TimeCrystalCity { quarters }, corridors, 1337)
}

#[test]
fn regional_365_day_conservation_and_determinism_oracle() {
    let mut a = build_six_quarter_region();
    let mut b = build_six_quarter_region();
    let initial_pop = a.total_population();
    let initial_money = a.total_money_cents();

    let mut total_shipped_year = 0_u64;
    let mut total_migrants_year = 0_u64;
    let mut seen_lead_kinds: BTreeSet<LeadKind> = BTreeSet::new();

    for day in 0..365_u32 {
        let schedule = [
            ((day * 5) % 90) as f32 / 100.0,
            if day % 23 == 0 { 0.90 } else { 0.10 },
            ((day * 9) % 100) as f32 / 100.0,
            if day % 31 == 0 { 1.0 } else { 0.20 },
            0.15,
        ];
        let ra = a.step_day(&schedule);
        let rb = b.step_day(&schedule);

        assert!(ra.is_conserved(), "day {day} violated conservation: {ra:?}");
        assert_eq!(a.cash_drift(), 0);
        assert_eq!(a.food_drift(), 0);
        assert_eq!(a.delta_total_population(), 0);
        assert_eq!(a.total_population(), initial_pop);
        assert_eq!(a.total_money_cents(), initial_money);
        assert_eq!(a.city().total_delta_cents(), 0);
        assert_eq!(ra, rb, "day {day} non-deterministic report");
        assert_eq!(a.checksum(), b.checksum(), "day {day} checksum mismatch");
        assert!(ra.leads.len() <= MAX_WORLD_LEADS);

        total_shipped_year += ra.trade.total_food_shipped;
        total_migrants_year += ra.migration.total_migrants;
        for lead in &ra.leads {
            assert!(lead.severity <= 100);
            seen_lead_kinds.insert(lead.kind);
        }
        if day % 73 == 0 || day == 364 {
            let ja = ra.to_json();
            let jb = rb.to_json();
            assert_eq!(ja, jb);
            assert_rfc8259(&ja);
        }
    }

    assert!(
        total_shipped_year > 0,
        "multi-hop trade must flow over 365 days"
    );
    assert!(
        total_migrants_year > 0,
        "migration waves must occur over 365 days"
    );
    assert!(
        seen_lead_kinds.len() >= 4,
        "expected rich lead variety: {seen_lead_kinds:?}"
    );
    // Disconnected island quarter 5 keeps its exact population across all 365 days.
    assert_eq!(a.city().quarters[5].population, 300);
    assert_eq!(a.to_json(), b.to_json());
    assert_rfc8259(&a.to_json());
}

#[test]
fn congestion_monotonic_throttling_and_blockade_cascade() {
    let levels = [0.0_f32, 0.25, 0.50, 0.75, 1.0];
    let mut prev_shipped = u64::MAX;
    let mut prev_migrants = u64::MAX;

    for &cong in &levels {
        let quarters = vec![
            TimeCrystalQuarter::new(0, 1_400, 0, 20, 80_000, 120_000, 5_000_000, 25_000_000),
            TimeCrystalQuarter::new(1, 600, 5_000, 450, 100_000, 50_000, 7_000_000, 20_000_000),
        ];
        let corridors = vec![RegionCorridor::new(0, 1, 160, 120)];
        let mut pulse = WorldPulse::new(TimeCrystalCity { quarters }, corridors, 501);
        let report = pulse.step_day(&[cong]);

        assert!(report.is_conserved());
        assert!(
            report.trade.total_food_shipped <= prev_shipped,
            "trade must monotonically decrease as congestion rises (cong={cong})"
        );
        assert!(
            report.migration.total_migrants <= prev_migrants,
            "migration must monotonically decrease as congestion rises (cong={cong})"
        );
        prev_shipped = report.trade.total_food_shipped;
        prev_migrants = report.migration.total_migrants;

        if cong >= 0.75 {
            assert!(
                report
                    .leads
                    .iter()
                    .any(|l| l.kind == LeadKind::CorridorBlockade),
                "expected CorridorBlockade at cong={cong}"
            );
        }
        if cong == 1.0 {
            assert_eq!(report.trade.total_food_shipped, 0);
            assert_eq!(report.migration.total_migrants, 0);
            assert_eq!(report.contagion.memes_propagated, 0);
        } else if cong == 0.0 {
            assert!(report.trade.total_food_shipped > 0);
            assert!(report.trade.highest_unit_price_cents > BASE_FOOD_PRICE_CENTS);
        }
    }
}

#[test]
fn macro_traffic_incident_to_regional_world_pulse_closed_loop() {
    let graph = SimpleRoadGraph::ring(4, 4);
    let mut traffic = MacroTraffic::from_graph(&graph);
    let city = TimeCrystalCity::metropolis(4, 600);
    let mut pulse = WorldPulse::from_road_graph(city, &graph, 808);
    assert_eq!(pulse.corridor_count(), 4);

    // Clear roads first.
    let calm_cong = pulse.sample_traffic_congestion(&graph, &traffic);
    assert!(calm_cong.iter().all(|&c| c == 0.0));
    let r_calm = pulse.step_day_with_traffic(&graph, &traffic);
    assert!(r_calm.is_conserved());

    // Inject major roadblock on edge 0 (links town 0 to towns 1 and 3).
    let _ = traffic.apply_incident(
        HostIncident::RoadBlock {
            edge: 0,
            severity_u8: 6,
        },
        14,
        None,
    );
    let blocked_cong = pulse.sample_traffic_congestion(&graph, &traffic);
    assert!(
        blocked_cong.iter().any(|&c| c >= 0.90),
        "expected >= 0.90 congestion from RoadBlock, got {blocked_cong:?}"
    );
    let r_blocked = pulse.step_day_with_traffic(&graph, &traffic);
    assert!(r_blocked.is_conserved());
    assert!(
        r_blocked
            .leads
            .iter()
            .any(|l| l.kind == LeadKind::CorridorBlockade)
    );

    // Verify AcousticRing and CrowdAcousticProfile reflect live alerts cleanly.
    let mut ring = AcousticRing::new();
    let count = pulse.emit_regional_acoustics(&mut ring);
    assert!(count > 0);
    assert!(ring.has_barge_in());

    let profile = pulse.quarter_acoustic_profile(0, 15.0).expect("Q0 profile");
    assert!(profile.ambient_db_spl.is_finite());
    assert!((30.0..=90.0).contains(&profile.ambient_db_spl));

    let dual = pulse.culture_field(0).expect("Q0 dual culture");
    let reaction = dual.eval_traits(PersonaTraits::from_resident(42, 0));
    assert!(reaction.is_finite() && (-1.0..=1.0).contains(&reaction));
}

#[test]
fn city_society_bridge_to_world_pulse_zero_unfold_convergence() {
    let city = City::new(19, 4, 8);
    let folded_bytes = city.bytes();
    let people = city.people();
    let bridge = CitySocietyBridge::from_city(&city);
    assert_eq!(city.bytes(), folded_bytes);
    assert_eq!(city.people(), people);

    let graph = SimpleRoadGraph::ring(8, 4);
    let mut pulse = WorldPulse::from_city_bridge_and_graph(&bridge, &graph, 909);
    assert_eq!(pulse.quarter_count(), 4);
    assert_eq!(pulse.total_population(), bridge.total_population());

    for day in 0..30_u32 {
        let cong: Vec<f32> = (0..pulse.corridor_count())
            .map(|i| (((day as usize * 7 + i * 19) % 100) as f32) / 100.0)
            .collect();
        let report = pulse.step_day(&cong);
        assert!(report.is_conserved());
        assert_eq!(pulse.city().total_delta_cents(), 0);
        if day == 29 {
            assert_rfc8259(&report.to_json());
            let encoded = report.to_postcard_bytes().expect("encode report");
            let decoded = WorldPulseReport::from_postcard_bytes(&encoded).expect("decode report");
            assert_eq!(report, decoded);
        }
    }
}

#[test]
fn hostile_inputs_empty_nan_inf_negative_zero_and_corrupt_postcard() {
    // 0-quarter empty world with OOB corridor and hostile congestion.
    let mut empty = WorldPulse::new(
        TimeCrystalCity::default(),
        vec![RegionCorridor::new(9, 12, 500, 100)],
        0,
    );
    let r_empty = empty.step_day(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0]);
    assert!(r_empty.is_conserved());
    assert_rfc8259(&r_empty.to_json());
    assert_rfc8259(&empty.to_json());

    // Multi-quarter world fed NaN, +/-inf, -0.0, negative, and >1.0 congestions.
    let mut hostile = build_six_quarter_region();
    let r_hostile = hostile.step_day(&[
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        -99.0,
        42.0,
        f32::NAN,
    ]);
    assert!(r_hostile.is_conserved());
    assert_rfc8259(&r_hostile.to_json());
    assert_rfc8259(&hostile.to_json());

    // Corrupt / truncated / trailing-byte postcard payloads must fail cleanly.
    let bytes = hostile.to_postcard_bytes().expect("encode hostile");
    assert!(WorldPulse::from_postcard_bytes(&[]).is_err());
    assert!(WorldPulse::from_postcard_bytes(&bytes[..bytes.len() / 2]).is_err());
    let mut extra = bytes.clone();
    extra.push(0x00);
    assert!(WorldPulse::from_postcard_bytes(&extra).is_err());
}

#[test]
fn postcard_mid_simulation_resume_matches_uninterrupted_run() {
    let mut continuous = build_six_quarter_region();
    let mut checkpointed = build_six_quarter_region();

    continuous.broadcast_media(
        0,
        MemeKind::News,
        OutletKind::Tv,
        10,
        "Dockworkers report \"record\" convoy\tfrom Q2\\valley",
    );
    checkpointed.broadcast_media(
        0,
        MemeKind::News,
        OutletKind::Tv,
        10,
        "Dockworkers report \"record\" convoy\tfrom Q2\\valley",
    );

    let congestion_for_day = |day: u32| {
        [
            ((day * 11) % 95) as f32 / 100.0,
            if day % 7 == 0 { 0.88 } else { 0.12 },
            ((day * 3) % 80) as f32 / 100.0,
            if day % 13 == 0 { 1.0 } else { 0.25 },
            0.10,
        ]
    };

    for day in 0..20_u32 {
        let c = congestion_for_day(day);
        let r1 = continuous.step_day(&c);
        let r2 = checkpointed.step_day(&c);
        assert_eq!(r1, r2);
    }

    let bytes = checkpointed.to_postcard_bytes().expect("serialize mid-run");
    let mut resumed = WorldPulse::from_postcard_bytes(&bytes).expect("deserialize mid-run");
    assert_eq!(continuous.checksum(), resumed.checksum());
    assert_eq!(continuous.to_json(), resumed.to_json());

    for day in 20..60_u32 {
        let c = congestion_for_day(day);
        let r1 = continuous.step_day(&c);
        let r2 = resumed.step_day(&c);
        assert!(r1.is_conserved());
        assert_eq!(r1, r2, "post-resume divergence on day {day}");
        assert_eq!(continuous.checksum(), resumed.checksum());
        if day == 59 {
            let j1 = r1.to_json();
            let j2 = r2.to_json();
            assert_eq!(j1, j2);
            assert_rfc8259(&j1);
        }
    }
}
