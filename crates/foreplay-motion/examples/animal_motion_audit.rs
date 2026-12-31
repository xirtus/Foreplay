// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure-Rust factory verifier CLI for Foreplay's procedural animal locomotion
//! modules (`animal::{water,fins,air,land,arms,jets}`).
//!
//! Instantiates every public species/preset constant across all 6 modules,
//! sweeps `dt` and `scale` (including degenerate `0.0`, `NaN`, and `-1.0`
//! inputs), captures panics via `catch_unwind`, counts `NaN`/`Inf`/panic
//! faults, measures peak finite joint velocity, and emits a deterministic JSON
//! pass/fail matrix.
//!
//! Usage:
//! ```bash
//! cargo run --release -p foreplay-motion --example animal_motion_audit -- --json
//! cargo run --release -p foreplay-motion --example animal_motion_audit -- --json --strict
//! ```

#![forbid(unsafe_code)]

use bevy_math::Vec3;
use foreplay_motion::animal::{Ask, air, arms, fins, jets, land, water};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::ExitCode;

const DTS: [(&str, f32); 5] = [
    ("0.0", 0.0),
    ("1/120", 1.0 / 120.0),
    ("0.25", 0.25),
    ("NaN", f32::NAN),
    ("-1.0", -1.0),
];

const SCALES: [f32; 4] = [0.0, 0.05, 1.0, 5.0];

const WATER_SPECIES: [(&str, &water::Way); 26] = [
    ("BOTTLENOSE", &water::BOTTLENOSE),
    ("ORCA", &water::ORCA),
    ("BELUGA", &water::BELUGA),
    ("MANATEE", &water::MANATEE),
    ("SPERM_WHALE", &water::SPERM_WHALE),
    ("BLUE_WHALE", &water::BLUE_WHALE),
    ("HUMPBACK", &water::HUMPBACK),
    ("BLUE_WHALE_CALF", &water::BLUE_WHALE_CALF),
    ("WHITE_SHARK", &water::WHITE_SHARK),
    ("REEF_SHARK", &water::REEF_SHARK),
    ("WHALE_SHARK", &water::WHALE_SHARK),
    ("LEOPARD_SHARK", &water::LEOPARD_SHARK),
    ("TROUT", &water::TROUT),
    ("SALMON", &water::SALMON),
    ("SARDINE", &water::SARDINE),
    ("JACK", &water::JACK),
    ("TUNA", &water::TUNA),
    ("MARLIN", &water::MARLIN),
    ("EEL", &water::EEL),
    ("ROWER", &water::ROWER),
    ("WRASSE", &water::WRASSE),
    ("BASS", &water::BASS),
    ("PUFFER", &water::PUFFER),
    ("ANGLERFISH", &water::ANGLERFISH),
    ("HALIBUT", &water::HALIBUT),
    ("SUNFISH", &water::SUNFISH),
];

const FINS_WINGS: [(&str, &fins::Wing); 2] = [
    ("MANTA", &fins::MANTA),
    ("BAT_RAY", &fins::BAT_RAY),
];

const FINS_RIMS: [(&str, &fins::Rim); 1] = [("STINGRAY", &fins::STINGRAY)];

const FINS_OARS: [(&str, &fins::Oar); 2] = [
    ("GREEN_TURTLE", &fins::GREEN_TURTLE),
    ("SEA_LION", &fins::SEA_LION),
];

const AIR_SPECIES: [(&str, &air::Way); 20] = [
    ("WESTERN_GULL", &air::WESTERN_GULL),
    ("PELICAN", &air::PELICAN),
    ("CORMORANT", &air::CORMORANT),
    ("TERN", &air::TERN),
    ("FRIGATEBIRD", &air::FRIGATEBIRD),
    ("CONDOR", &air::CONDOR),
    ("EAGLE", &air::EAGLE),
    ("SANDHILL", &air::SANDHILL),
    ("ROADRUNNER", &air::ROADRUNNER),
    ("MALLARD", &air::MALLARD),
    ("GREYLAG", &air::GREYLAG),
    ("GOBBLER", &air::GOBBLER),
    ("HAWK", &air::HAWK),
    ("VULTURE", &air::VULTURE),
    ("GRIFFON", &air::GRIFFON),
    ("CROW", &air::CROW),
    ("OWL", &air::OWL),
    ("FLAMINGO", &air::FLAMINGO),
    ("MACAW", &air::MACAW),
    ("TOUCAN", &air::TOUCAN),
];

const AIR_DIVERS: [(&str, &air::Diver); 3] = [
    ("EMPEROR_PENGUIN", &air::EMPEROR_PENGUIN),
    ("KING_PENGUIN", &air::KING_PENGUIN),
    ("AFRICAN_PENGUIN", &air::AFRICAN_PENGUIN),
];

const LAND_SPECIES: [(&str, &land::Way); 17] = [
    ("DOG", &land::DOG),
    ("CAT", &land::CAT),
    ("HORSE", &land::HORSE),
    ("DEER", &land::DEER),
    ("BEAR", &land::BEAR),
    ("RACCOON", &land::RACCOON),
    ("MOUSE", &land::MOUSE),
    ("HARE", &land::HARE),
    ("SQUIRREL", &land::SQUIRREL),
    ("CAMEL", &land::CAMEL),
    ("HIPPO", &land::HIPPO),
    ("CROCODILE", &land::CROCODILE),
    ("ALLIGATOR", &land::ALLIGATOR),
    ("ELEPHANT", &land::ELEPHANT),
    ("OX", &land::OX),
    ("GIRAFFE", &land::GIRAFFE),
    ("PIG", &land::PIG),
];

#[derive(Default)]
struct CaseProbe {
    nan_count: usize,
    inf_count: usize,
    max_vel: f32,
}

impl CaseProbe {
    #[inline]
    fn check(&mut self, v: f32) {
        if v.is_nan() {
            self.nan_count += 1;
        } else if v.is_infinite() {
            self.inf_count += 1;
        }
    }

    #[inline]
    fn check_vec3(&mut self, v: Vec3) {
        self.check(v.x);
        self.check(v.y);
        self.check(v.z);
    }

    #[inline]
    fn check_quat(&mut self, q: bevy_math::Quat) {
        self.check(q.x);
        self.check(q.y);
        self.check(q.z);
        self.check(q.w);
    }

    #[inline]
    fn record_vel(&mut self, vel: f32) {
        if vel.is_finite() && vel > self.max_vel {
            self.max_vel = vel;
        }
    }

    fn reason(&self) -> Option<String> {
        if self.nan_count > 0 && self.inf_count > 0 {
            Some(format!("nan={} inf={}", self.nan_count, self.inf_count))
        } else if self.nan_count > 0 {
            Some(format!("nan={}", self.nan_count))
        } else if self.inf_count > 0 {
            Some(format!("inf={}", self.inf_count))
        } else {
            None
        }
    }
}

struct Failure {
    module: &'static str,
    species: &'static str,
    dt: &'static str,
    scale: f32,
    kind: &'static str,
    reason: String,
}

#[derive(Default)]
struct ModuleStats {
    species: usize,
    total: usize,
    passed: usize,
    nan_count: usize,
    inf_count: usize,
    panic_count: usize,
    max_joint_vel: f32,
}

struct AuditReport {
    total_cases: usize,
    passed_cases: usize,
    nan_count: usize,
    inf_count: usize,
    panic_count: usize,
    max_joint_vel: f32,
    failures: Vec<Failure>,
}

impl AuditReport {
    fn run_case<F>(
        &mut self,
        mod_stats: &mut ModuleStats,
        module: &'static str,
        species: &'static str,
        dt_label: &'static str,
        scale: f32,
        f: F,
    ) where
        F: FnOnce(&mut CaseProbe),
    {
        self.total_cases += 1;
        mod_stats.total += 1;

        let mut probe = CaseProbe::default();
        let res = catch_unwind(AssertUnwindSafe(|| f(&mut probe)));
        match res {
            Ok(()) => {
                if probe.max_vel > self.max_joint_vel {
                    self.max_joint_vel = probe.max_vel;
                }
                if probe.max_vel > mod_stats.max_joint_vel {
                    mod_stats.max_joint_vel = probe.max_vel;
                }
                self.nan_count += probe.nan_count;
                self.inf_count += probe.inf_count;
                mod_stats.nan_count += probe.nan_count;
                mod_stats.inf_count += probe.inf_count;
                if let Some(reason) = probe.reason() {
                    let kind = if probe.nan_count > 0 { "nan" } else { "inf" };
                    self.failures.push(Failure {
                        module,
                        species,
                        dt: dt_label,
                        scale,
                        kind,
                        reason,
                    });
                } else {
                    self.passed_cases += 1;
                    mod_stats.passed += 1;
                }
            }
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| payload.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "panic".to_string());
                self.panic_count += 1;
                mod_stats.panic_count += 1;
                self.failures.push(Failure {
                    module,
                    species,
                    dt: dt_label,
                    scale,
                    kind: "panic",
                    reason: msg,
                });
            }
        }
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn print_help() {
    println!(
        "animal_motion_audit — pure-Rust verifier for foreplay_motion::animal\n\
         \n\
         Usage:\n\
           animal_motion_audit [--json] [--strict] [--help]\n\
         \n\
         Options:\n\
           --json    Emit deterministic JSON pass/fail matrix (default)\n\
           --strict  Exit with code 1 if any case fails\n\
           --help    Show this help message"
    );
}

fn main() -> ExitCode {
    let mut strict = false;
    let mut want_json = true;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--help" | "-h" => {
                print_help();
                return ExitCode::SUCCESS;
            }
            "--json" => want_json = true,
            "--strict" => strict = true,
            other => {
                eprintln!("unknown argument: {other}");
                print_help();
                return ExitCode::from(2);
            }
        }
    }

    let mut report = AuditReport {
        total_cases: 0,
        passed_cases: 0,
        nan_count: 0,
        inf_count: 0,
        panic_count: 0,
        max_joint_vel: 0.0,
        failures: Vec::new(),
    };

    // 1. animal::water (26 Way presets)
    let mut st_water = ModuleStats {
        species: WATER_SPECIES.len(),
        ..ModuleStats::default()
    };
    for &(name, way) in &WATER_SPECIES {
        for &scale in &SCALES {
            for &(dt_label, dt) in &DTS {
                report.run_case(&mut st_water, "water", name, dt_label, scale, |p| {
                    let mut beat = water::Beat::new(0.25);
                    let mut speed = 0.4 * scale;
                    for _ in 0..2 {
                        let next = beat.step(way, scale, dt, speed, 0.8 * scale, false);
                        p.check(next);
                        if dt.is_finite() && dt > 0.0 && speed.is_finite() && next.is_finite() {
                            p.record_vel((next - speed).abs() / dt);
                        }
                        speed = next;
                        p.check(beat.phase);
                    }
                });
            }
        }
    }

    // 2. animal::fins (2 Wing + 1 Rim + 2 Oar = 5 presets)
    let mut st_fins = ModuleStats {
        species: FINS_WINGS.len() + FINS_RIMS.len() + FINS_OARS.len(),
        ..ModuleStats::default()
    };
    for &(name, wing) in &FINS_WINGS {
        for &scale in &SCALES {
            for &(dt_label, dt) in &DTS {
                report.run_case(&mut st_fins, "fins", name, dt_label, scale, |p| {
                    let speed = 1.2 * scale;
                    let rate = wing.rate(speed);
                    p.check(rate);
                    let mut ride = fins::Ride::default();
                    let phase0 = 0.15;
                    let phase1 = phase0 + rate * dt;
                    let f0 = wing.folds([0.1, 0.25, 0.42], phase0, 1.0);
                    let f1 = wing.folds([0.1, 0.25, 0.42], phase1, 1.0);
                    for k in 0..3 {
                        for c in 0..2 {
                            p.check(f0[k][c]);
                            p.check(f1[k][c]);
                            if dt.is_finite() && dt > 0.0 && f0[k][c].is_finite() && f1[k][c].is_finite() {
                                p.record_vel((f1[k][c] - f0[k][c]).abs() / dt);
                            }
                        }
                    }
                    ride.step(dt, wing.push(phase1), wing.usual(), 0.2 * scale, rate);
                    p.check(ride.surge());
                    p.check(ride.up());
                    p.check(ride.nod());
                });
            }
        }
    }
    for &(name, rim) in &FINS_RIMS {
        for &scale in &SCALES {
            for &(dt_label, dt) in &DTS {
                report.run_case(&mut st_fins, "fins", name, dt_label, scale, |p| {
                    let speed = 0.8 * scale;
                    let rate = rim.rate(speed);
                    p.check(rate);
                    p.check(rim.waves(speed));
                    let h0 = rim.high(0.5, 0.2, speed);
                    let h1 = rim.high(0.5, 0.2 + rate * dt, speed);
                    p.check(h0);
                    p.check(h1);
                    if dt.is_finite() && dt > 0.0 && h0.is_finite() && h1.is_finite() {
                        p.record_vel((h1 - h0).abs() / dt);
                    }
                });
            }
        }
    }
    for &(name, oar) in &FINS_OARS {
        for &scale in &SCALES {
            for &(dt_label, dt) in &DTS {
                report.run_case(&mut st_fins, "fins", name, dt_label, scale, |p| {
                    let speed = 1.0 * scale;
                    let rate = oar.rate(speed);
                    p.check(rate);
                    p.check(oar.glide(speed));
                    p.check(oar.usual(speed));
                    let a0 = oar.at_with_speed(0.25, speed);
                    let a1 = oar.at_with_speed(0.25 + rate * dt, speed);
                    p.check_vec3(a0);
                    p.check_vec3(a1);
                    p.check(oar.push(0.25));
                    if dt.is_finite() && dt > 0.0 && a0.is_finite() && a1.is_finite() {
                        p.record_vel((a1 - a0).length() / dt);
                    }
                });
            }
        }
    }

    // 3. animal::air (20 Way + 3 Diver = 23 presets)
    let mut st_air = ModuleStats {
        species: AIR_SPECIES.len() + AIR_DIVERS.len(),
        ..ModuleStats::default()
    };
    for &(name, way) in &AIR_SPECIES {
        for &scale in &SCALES {
            for &(dt_label, dt) in &DTS {
                report.run_case(&mut st_air, "air", name, dt_label, scale, |p| {
                    let wing = air::Wing {
                        bones: [0.18 * scale, 0.24 * scale, 0.32 * scale],
                    };
                    let rate = way.rate(0.5);
                    p.check(rate);
                    p.check(way.stroke(0.5));
                    let l0 = way.limb(wing, 0.25, 1.0, 0.5);
                    let l1 = way.limb(wing, 0.25 + rate * dt, 1.0, 0.5);
                    for j in 0..3 {
                        p.check_quat(l0.joints[j]);
                        p.check_quat(l1.joints[j]);
                        if dt.is_finite() && dt > 0.0 && l0.joints[j].is_finite() && l1.joints[j].is_finite() {
                            p.record_vel(l0.joints[j].angle_between(l1.joints[j]) / dt);
                        }
                    }
                    p.check(l1.tip);
                    p.check(l1.rise);
                    p.check(l1.nod);
                    let fl = way.floats(dt, 0.3);
                    p.check(fl.roll);
                    p.check(fl.nod);
                });
            }
        }
    }
    for &(name, diver) in &AIR_DIVERS {
        for &scale in &SCALES {
            for &(dt_label, dt) in &DTS {
                report.run_case(&mut st_air, "air", name, dt_label, scale, |p| {
                    let v = diver.speed * scale;
                    let b = diver.beats;
                    p.check(v);
                    p.check(b);
                    let _ = dt;
                });
            }
        }
    }

    // 4. animal::land (17 Way presets)
    let mut st_land = ModuleStats {
        species: LAND_SPECIES.len(),
        ..ModuleStats::default()
    };
    for &(name, way) in &LAND_SPECIES {
        for &scale in &SCALES {
            for &(dt_label, dt) in &DTS {
                report.run_case(&mut st_land, "land", name, dt_label, scale, |p| {
                    let v0 = 0.8 * scale;
                    let v1 = v0 + 0.5 * dt * scale;
                    let s0 = way.stride(v0);
                    let s1 = way.stride(v1);
                    let st0 = way.stands(v0);
                    let st1 = way.stands(v1);
                    p.check(s0);
                    p.check(s1);
                    p.check(st0);
                    p.check(st1);
                    if dt.is_finite() && dt > 0.0 && s0.is_finite() && s1.is_finite() {
                        p.record_vel((s1 - s0).abs() / dt);
                    }
                });
            }
        }
    }

    // 5. animal::arms (Octopus)
    let mut st_arms = ModuleStats {
        species: 1,
        ..ModuleStats::default()
    };
    for &scale in &SCALES {
        for &(dt_label, dt) in &DTS {
            report.run_case(&mut st_arms, "arms", "OCTOPUS", dt_label, scale, |p| {
                let mut o = arms::Octopus::new(
                    arms::eight(0.40 * scale, 0.25 * scale),
                    0.25 * scale,
                    Vec3::ZERO,
                    0.2,
                    0.3,
                );
                o.sits(|_| 0.0);
                let prev = o.arm(0);
                o.step(
                    dt,
                    Ask {
                        place: Vec3::new(1.2, 0.2, 0.6),
                        hurry: false,
                    },
                    |_| 0.0,
                );
                let next = o.arm(0);
                p.check_vec3(o.at);
                p.check_vec3(o.vel);
                p.check_quat(o.trunk().0);
                p.check(o.full());
                p.check_quat(o.aim());
                for (a, b) in prev.iter().zip(next.iter()) {
                    p.check_vec3(b.at);
                    p.check_quat(b.turn);
                    p.check(b.thick);
                    if dt.is_finite() && dt > 0.0 && a.turn.is_finite() && b.turn.is_finite() {
                        p.record_vel(a.turn.angle_between(b.turn) / dt);
                    }
                }
            });
        }
    }

    // 6. animal::jets (Squid)
    let mut st_jets = ModuleStats {
        species: 1,
        ..ModuleStats::default()
    };
    for &scale in &SCALES {
        for &(dt_label, dt) in &DTS {
            report.run_case(&mut st_jets, "jets", "SQUID", dt_label, scale, |p| {
                let long = 0.15 * scale;
                let r = jets::Rates::of(long);
                p.check(r.jets);
                p.check(r.fins);
                p.check(r.turns_round);
                p.check(r.steady);
                p.check(r.dash);
                p.check(r.turn);
                let mut s = jets::Squid::new(long, Vec3::ZERO, 0.25, 0.4);
                let t0 = s.turn;
                s.strike();
                s.go(dt, Vec3::new(0.4, 0.1, 0.3), Some(Vec3::Z * 5.0), true);
                let h = s.held();
                p.check_vec3(s.at);
                p.check_vec3(s.vel);
                p.check_quat(s.turn);
                p.check(h.wave);
                p.check(h.beat);
                p.check(h.wrap);
                p.check(h.wide);
                p.check(h.aim);
                p.check(h.sag);
                p.check(h.side);
                p.check(h.tight);
                p.check(h.flare);
                p.check(h.strike);
                for d in h.drift {
                    p.check(d.x);
                    p.check(d.y);
                }
                if dt.is_finite() && dt > 0.0 && t0.is_finite() && s.turn.is_finite() {
                    p.record_vel(t0.angle_between(s.turn) / dt);
                }
            });
        }
    }

    let modules = [
        ("water", &st_water),
        ("fins", &st_fins),
        ("air", &st_air),
        ("land", &st_land),
        ("arms", &st_arms),
        ("jets", &st_jets),
    ];
    let species_covered: usize = modules.iter().map(|(_, s)| s.species).sum();
    let failed_cases = report.total_cases - report.passed_cases;

    if want_json {
        println!("{{");
        println!("  \"species_covered\": {species_covered},");
        println!("  \"total_cases\": {},", report.total_cases);
        println!("  \"passed_cases\": {},", report.passed_cases);
        println!("  \"failed_cases\": {failed_cases},");
        println!("  \"nan_count\": {},", report.nan_count);
        println!("  \"inf_count\": {},", report.inf_count);
        println!("  \"panic_count\": {},", report.panic_count);
        println!("  \"max_joint_vel\": {:.4},", report.max_joint_vel);
        println!("  \"modules\": {{");
        for (idx, (name, st)) in modules.iter().enumerate() {
            let comma = if idx + 1 < modules.len() { "," } else { "" };
            println!(
                "    \"{name}\": {{\"species\": {}, \"total\": {}, \"passed\": {}, \"nan_count\": {}, \"inf_count\": {}, \"panic_count\": {}, \"max_joint_vel\": {:.4}}}{comma}",
                st.species, st.total, st.passed, st.nan_count, st.inf_count, st.panic_count, st.max_joint_vel
            );
        }
        println!("  }},");
        println!("  \"failures\": [");
        for (idx, f) in report.failures.iter().enumerate() {
            let comma = if idx + 1 < report.failures.len() { "," } else { "" };
            println!(
                "    {{\"module\": \"{}\", \"species\": \"{}\", \"dt\": \"{}\", \"scale\": {}, \"kind\": \"{}\", \"reason\": \"{}\"}}{comma}",
                f.module,
                f.species,
                f.dt,
                f.scale,
                f.kind,
                json_escape(&f.reason)
            );
        }
        println!("  ]");
        println!("}}");
    }

    if strict && failed_cases > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    }
}
