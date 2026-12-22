//! Fixed-tick vehicle and CausalFields traces for the MrsDaisy driving lab.
//!
//! `cargo run -p foreplay-gameplay --example mrsdaisy -- all > trace.csv`
//!
//! The trace contains one row per wheel per tick. Lane and vehicle outcomes are
//! repeated for each wheel so a filtered wheel trace is self-contained.

use std::env;
use std::error::Error;
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;

use bevy_math::Vec3;
use foreplay_core::causal_field::{
    FieldCellCoord, ResponseCardId, ResponsePalette, WorldField, WorldFieldCell32,
};
use foreplay_gameplay::camp_road::CampRoad;
use foreplay_gameplay::drift::{
    DriftDiscard, DriftEvent, DriftFrame, DriftJudge, DriftPhase, DriftSample,
};
use foreplay_gameplay::testworld::{SolidBox, TestWorld};
use foreplay_gameplay::vehicle::{Vehicle, VehicleArchetype, VehicleEvent, VehicleInput};
use foreplay_gameplay::{ContactFeedback, SIM_DT, WorldQuery};

const HEADER: &str = "scenario,tick,time_s,wheel,throttle,brake,steer,handbrake,x_m,z_m,speed_mps,yaw_rad,drift_angle_rad,grounded_wheels,gear,impact_ns,drift_phase,pending_points,banked_points,links,drift_event,load_n,slip_mps,tire_force_n,slip_work_j,road_mu,water_depth_m,field_applied,heat_delta_c,compaction_delta,rut_delta_m,profile,requested_steer,steer_trim,y_m,yaw_rate_rad_s,wheel_sink_m,wheel_sidewall_m,wheel_edge,wheel_compression_m,wheel_contact_y_m";
const WHEEL_NAMES: [&str; 4] = ["fl", "fr", "rl", "rr"];
const CURB_HEIGHT_M: f32 = 0.14;
const TRIAL_EXIT_M: f32 = 16.0;

#[path = "mrsdaisy/freeze_thaw.rs"]
mod freeze_thaw;
#[path = "mrsdaisy/guidance.rs"]
mod guidance;
#[path = "mrsdaisy/handling.rs"]
mod handling;
use handling::{DriverProfile, Recovery};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scenario {
    CleanRoll,
    Scrub,
    DryBrake,
    WetBrake,
    LinkedDrift,
    DryLinkedDrift,
    WetLinkedDrift,
    SpinRecovery,
    CurbPass,
    FirmCrawl,
    MudCrawl,
    CampRoad,
}

impl Scenario {
    const ALL: [Self; 6] = [
        Self::CleanRoll,
        Self::Scrub,
        Self::DryBrake,
        Self::WetBrake,
        Self::LinkedDrift,
        Self::SpinRecovery,
    ];
    const HANDLING: [Self; 7] = [
        Self::LinkedDrift,
        Self::SpinRecovery,
        Self::DryLinkedDrift,
        Self::WetLinkedDrift,
        Self::CurbPass,
        Self::FirmCrawl,
        Self::MudCrawl,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::CleanRoll => "clean-roll",
            Self::Scrub => "lateral-scrub",
            Self::DryBrake => "dry-brake",
            Self::WetBrake => "wet-brake",
            Self::LinkedDrift => "linked-drift",
            Self::DryLinkedDrift => "dry-linked-drift",
            Self::WetLinkedDrift => "wet-linked-drift",
            Self::SpinRecovery => "spin-recovery",
            Self::CurbPass => "curb-pass",
            Self::FirmCrawl => "firm-crawl",
            Self::MudCrawl => "mud-crawl",
            Self::CampRoad => "camp-road",
        }
    }

    fn ticks(self) -> u32 {
        match self {
            Self::CleanRoll | Self::Scrub => 120,
            Self::DryBrake | Self::WetBrake => 600,
            Self::LinkedDrift | Self::DryLinkedDrift | Self::WetLinkedDrift => 1130,
            Self::SpinRecovery => 1430,
            Self::CurbPass => 600,
            Self::FirmCrawl | Self::MudCrawl => 1500,
            Self::CampRoad => 2500,
        }
    }

    fn field(self) -> WorldField {
        let mut field = WorldField::new(2.0);
        // Keep the established stock drift and spin replays on the asphalt fallback.
        if matches!(
            self,
            Self::LinkedDrift | Self::SpinRecovery | Self::CurbPass | Self::CampRoad
        ) {
            return field;
        }
        let card = if self == Self::MudCrawl {
            ResponseCardId::MuddyLoam
        } else {
            ResponseCardId::Granite
        };
        let mut cell = WorldFieldCell32::with_card(card, 18.0);
        if matches!(self, Self::WetBrake | Self::WetLinkedDrift) {
            cell.set_moisture(0.68);
            cell.set_liquid_fraction(0.02);
            cell.set_water_depth_m(0.002);
        }
        if self == Self::MudCrawl {
            cell.set_moisture(0.48);
        }
        let (x_bounds, z_bounds) = if matches!(self, Self::FirmCrawl | Self::MudCrawl) {
            (-4..=4, -2..=14)
        } else {
            (-55..=55, -35..=150)
        };
        for x in x_bounds {
            for z in z_bounds.clone() {
                let approach = self == Self::MudCrawl && z < 2;
                let surface = if approach {
                    WorldFieldCell32::with_card(ResponseCardId::Granite, 18.0)
                } else {
                    cell
                };
                field.set_cell(FieldCellCoord { x, y: 0, z }, surface);
            }
        }
        field
    }

    fn initialize(self, car: &mut Vehicle, world: &dyn WorldQuery) {
        car.occupied = true;
        for _ in 0..180 {
            car.step_120hz(&VehicleInput::default(), world);
        }
        // Rolling and braking fixtures need identical initial speeds. Drift
        // runs start at rest and reach entry speed under physical drivetrain force.
        let speed = match self {
            Self::CleanRoll | Self::Scrub => 12.0,
            Self::DryBrake | Self::WetBrake => 24.0,
            Self::CurbPass => 3.0,
            _ => return,
        };
        car.vel = Vec3::Z * speed;
        if self == Self::Scrub {
            car.vel.x = 4.0;
        }
        for wheel in &mut car.wheels {
            wheel.omega = speed / car.spec.wheel_radius_m;
        }
    }

    fn input(self, tick: u32, car: &Vehicle, angle: f32) -> VehicleInput {
        match self {
            Self::CleanRoll | Self::Scrub => VehicleInput::default(),
            Self::DryBrake | Self::WetBrake => VehicleInput {
                brake: if car.forward_speed() > 0.85 { 1.0 } else { 0.0 },
                ..Default::default()
            },
            Self::LinkedDrift | Self::DryLinkedDrift | Self::WetLinkedDrift => match tick {
                0..=659 => VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                660..=749 => VehicleInput {
                    throttle: 0.85,
                    steer: 1.0,
                    handbrake: true,
                    ..Default::default()
                },
                750..=799 => VehicleInput {
                    throttle: 0.85,
                    steer: -1.0,
                    ..Default::default()
                },
                800..=889 => VehicleInput {
                    throttle: 0.85,
                    steer: -1.0,
                    handbrake: true,
                    ..Default::default()
                },
                970..=999 => VehicleInput {
                    throttle: 0.48,
                    steer: 0.55,
                    ..Default::default()
                },
                _ => VehicleInput {
                    throttle: 0.48,
                    steer: (-angle * 1.6).clamp(-0.7, 0.7),
                    ..Default::default()
                },
            },
            Self::SpinRecovery => match tick {
                0..=659 => VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                660..=779 => VehicleInput {
                    throttle: 0.60,
                    steer: 1.0,
                    handbrake: true,
                    ..Default::default()
                },
                780..=809 => VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                810..=1027 => VehicleInput {
                    throttle: 1.0,
                    steer: -1.0,
                    handbrake: true,
                    ..Default::default()
                },
                _ => VehicleInput {
                    throttle: 0.45,
                    steer: (-angle * 1.4).clamp(-0.75, 0.75),
                    ..Default::default()
                },
            },
            Self::CurbPass => VehicleInput {
                throttle: (0.4 * (3.0 - car.forward_speed())).clamp(0.0, 0.65),
                ..Default::default()
            },
            Self::FirmCrawl | Self::MudCrawl => VehicleInput {
                throttle: if car.pos.z < TRIAL_EXIT_M {
                    (0.50 * (2.5 - car.forward_speed())).clamp(0.0, 0.85)
                } else {
                    0.0
                },
                brake: if car.pos.z >= TRIAL_EXIT_M { 1.0 } else { 0.0 },
                ..Default::default()
            },
            Self::CampRoad => VehicleInput::default(),
        }
    }

    fn fixture(self) -> TestWorld {
        match self {
            Self::CurbPass => {
                let mut world = TestWorld::flat();
                // The wheels on one side cross a low solid curb while the other side stays level.
                world.boxes.push(SolidBox {
                    min: Vec3::new(0.0, -1.0, 6.0),
                    max: Vec3::new(2.5, CURB_HEIGHT_M, 11.0),
                });
                world
            }
            Self::FirmCrawl | Self::MudCrawl => {
                TestWorld::with_ground(|_, z| 0.12 * z.clamp(0.0, 18.0))
            }
            _ => TestWorld::flat(),
        }
    }
}

fn camp_input(road: &CampRoad, car: &Vehicle) -> VehicleInput {
    let station = road.sample(car.pos.x, car.pos.z).station_m;
    let speed = car.forward_speed();
    let lookahead = 4.0 + speed.max(0.0) * 0.45;
    let target = road
        .station((station + lookahead).min(road.length_m()))
        .point_at_offset(0.0);
    let forward = car.forward().with_y(0.0).normalize_or(Vec3::Z);
    let direction = (target - car.pos).with_y(0.0).normalize_or(forward);
    let heading_error = forward.cross(direction).y.atan2(forward.dot(direction));
    let target_speed = (road.length_m() - station - 3.0).clamp(0.0, 10.0);
    let speed_error = target_speed - speed;
    VehicleInput {
        throttle: (0.35 * speed_error).clamp(0.0, 0.65),
        brake: if speed > 0.85 {
            (-0.25 * speed_error).clamp(0.0, 0.8)
        } else {
            0.0
        },
        steer: (-1.8 * heading_error).clamp(-0.9, 0.9),
        ..Default::default()
    }
}

#[derive(Default)]
struct Summary {
    work_j: f32,
    heat_c: f32,
    max_angle_rad: f32,
    max_links: u32,
    banked_points: u32,
    spins: u32,
    first_contact_mu: Option<f32>,
    stop_distance_m: Option<f32>,
    final_angle_rad: f32,
    final_speed_mps: f32,
    road_progress_m: f32,
    road_max_offset_m: f32,
    recovery: Recovery,
    travel_m: f32,
    trial_exit_s: Option<f32>,
    max_contact_y_m: f32,
    edge_ticks: u32,
    max_sink_m: f32,
    max_rut_m: f32,
    max_water_m: f32,
    max_compression_m: f32,
    max_impact_ns: f32,
}

#[derive(Clone, Copy, Default)]
struct Setup {
    relaxation_m: f32,
    profile: DriverProfile,
}

#[derive(Clone, Copy)]
struct DriveInput {
    profile: DriverProfile,
    requested_steer: f32,
    applied: VehicleInput,
}

fn emit(
    output: &mut impl Write,
    scenario: Scenario,
    tick: u32,
    drive: DriveInput,
    car: &Vehicle,
    frame: &DriftFrame,
    sample: DriftSample,
    feedback: &[ContactFeedback; 4],
) -> io::Result<()> {
    let input = drive.applied;
    let phase = match frame.phase {
        DriftPhase::Idle => "idle",
        DriftPhase::Sliding => "sliding",
        DriftPhase::Transition => "transition",
    };
    let (event, links) = match frame.event {
        Some(DriftEvent::Banked { links, .. }) => ("banked", links),
        Some(DriftEvent::Discarded {
            reason: DriftDiscard::Spin,
            ..
        }) => ("spin", frame.links),
        Some(DriftEvent::Discarded {
            reason: DriftDiscard::Expired,
            ..
        }) => ("expired", frame.links),
        Some(DriftEvent::Discarded {
            reason: DriftDiscard::Impact,
            ..
        }) => ("impact", frame.links),
        None => ("", frame.links),
    };
    for (i, name) in WHEEL_NAMES.iter().enumerate() {
        let wheel = &car.wheels[i];
        let (load, slip, force, work) =
            car.wheel_contact_telemetry()[i].map_or((0.0, 0.0, 0.0, 0.0), |t| {
                (
                    t.load_n,
                    t.tread_slip_velocity_mps.length(),
                    t.tire_force_n.length(),
                    t.slip_work_j,
                )
            });
        let field = feedback[i];
        writeln!(
            output,
            "{},{},{:.6},{name},{:.4},{:.4},{:.4},{},{:.5},{:.5},{:.5},{:.6},{:.6},{},{},{:.4},{phase},{},{},{links},{event},{load:.4},{slip:.6},{force:.4},{work:.6},{:.5},{:.5},{},{:.8},{:.8},{:.8},{},{:.5},{:.5},{:.5},{:.6},{:.6},{:.6},{},{:.6},{:.6}",
            scenario.name(),
            tick,
            tick as f32 * SIM_DT,
            input.throttle,
            input.brake,
            input.steer,
            u8::from(input.handbrake),
            car.pos.x,
            car.pos.z,
            frame.speed_mps,
            car.yaw(),
            frame.angle_rad,
            sample.grounded_wheels,
            car.gear,
            sample.impact_impulse_ns,
            frame.pending_points,
            frame.banked_points,
            wheel.response.mu_static_long,
            wheel.water,
            u8::from(field.applied),
            field.heat_delta_c,
            field.compaction_delta,
            field.rut_delta_m,
            drive.profile.name(),
            drive.requested_steer,
            input.steer - drive.requested_steer,
            car.pos.y,
            car.ang.y,
            wheel.sink,
            wheel.sidewall,
            u8::from(wheel.edge),
            wheel.compression,
            if wheel.contact {
                wheel.contact_point.y
            } else {
                0.0
            },
        )?;
    }
    Ok(())
}

fn run(
    scenario: Scenario,
    setup: Setup,
    output: &mut impl Write,
) -> Result<Summary, Box<dyn Error>> {
    let fixture = scenario.fixture();
    let road = (scenario == Scenario::CampRoad).then(CampRoad::default);
    let (world, start, yaw): (&dyn WorldQuery, _, _) = if let Some(road) = &road {
        let start = road.station(2.0);
        (road, start.center, start.heading_rad)
    } else {
        (&fixture, Vec3::ZERO, 0.0)
    };
    let mut field = scenario.field();
    let palette = ResponsePalette::curated_default();
    let archetype = match scenario {
        Scenario::CurbPass | Scenario::FirmCrawl | Scenario::MudCrawl => {
            VehicleArchetype::Outlander4x4
        }
        _ => VehicleArchetype::VanguardMuscle,
    };
    let mut car = Vehicle::new(archetype, start, yaw, world);
    car.set_lateral_relaxation_length_m(setup.relaxation_m);
    scenario.initialize(&mut car, world);
    let start_z = car.pos.z;
    let mut judge = DriftJudge::default();
    let mut summary = Summary::default();
    let mut angle = 0.0;
    for tick in 1..=scenario.ticks() {
        let requested = road.as_ref().map_or_else(
            || scenario.input(tick - 1, &car, angle),
            |road| camp_input(road, &car),
        );
        let input = summary
            .recovery
            .input(setup.profile, requested, tick, &car, angle);
        let feedback = car.step_120hz_causal(&input, world, &mut field, &palette);
        let sample = DriftSample {
            forward: car.forward(),
            velocity: car.vel,
            grounded_wheels: car.wheel_contact_telemetry().iter().flatten().count() as u8,
            impact_impulse_ns: car
                .events()
                .iter()
                .filter_map(|event| match event {
                    VehicleEvent::Impact { impulse, .. } => Some(*impulse),
                    _ => None,
                })
                .fold(0.0, f32::max),
        };
        let frame = judge.step(sample);
        summary
            .recovery
            .observe(tick, &car, &frame, sample.grounded_wheels);
        angle = frame.angle_rad;
        summary.final_angle_rad = angle;
        summary.final_speed_mps = frame.speed_mps;
        summary.travel_m = car.pos.z - start_z;
        if summary.travel_m >= TRIAL_EXIT_M {
            summary.trial_exit_s.get_or_insert(tick as f32 * SIM_DT);
        }
        summary.max_impact_ns = summary.max_impact_ns.max(sample.impact_impulse_ns);
        summary.edge_ticks += u32::from(car.wheels.iter().any(|wheel| wheel.contact && wheel.edge));
        for wheel in car.wheels.iter().filter(|wheel| wheel.contact) {
            summary.max_contact_y_m = summary.max_contact_y_m.max(wheel.contact_point.y);
            summary.max_sink_m = summary.max_sink_m.max(wheel.sink);
            summary.max_rut_m = summary.max_rut_m.max(wheel.response.rut_depth_m);
            summary.max_water_m = summary.max_water_m.max(wheel.water);
            summary.max_compression_m = summary.max_compression_m.max(wheel.compression);
        }
        if let Some(road) = &road {
            let position = road.sample(car.pos.x, car.pos.z);
            summary.road_progress_m = position.station_m;
            summary.road_max_offset_m = summary.road_max_offset_m.max(position.offset_m.abs());
        }
        if !car.pos.is_finite() || !car.vel.is_finite() || !angle.is_finite() {
            return Err(format!(
                "{} produced an invalid state at tick {tick}",
                scenario.name()
            )
            .into());
        }
        summary.work_j += car
            .wheel_contact_telemetry()
            .iter()
            .flatten()
            .map(|t| t.slip_work_j)
            .sum::<f32>();
        summary.heat_c += feedback
            .iter()
            .map(|feedback| feedback.heat_delta_c)
            .sum::<f32>();
        if sample.grounded_wheels >= 3 && frame.speed_mps >= 3.0 {
            summary.max_angle_rad = summary.max_angle_rad.max(angle.abs());
        }
        summary.max_links = summary.max_links.max(frame.links);
        summary.banked_points = frame.banked_points;
        if let Some(DriftEvent::Banked { links, .. }) = frame.event {
            summary.max_links = summary.max_links.max(links);
        }
        if matches!(
            frame.event,
            Some(DriftEvent::Discarded {
                reason: DriftDiscard::Spin,
                ..
            })
        ) {
            summary.spins += 1;
        }
        if sample.grounded_wheels > 0 && car.wheels[0].contact {
            summary
                .first_contact_mu
                .get_or_insert(car.wheels[0].response.mu_static_long);
        }
        if matches!(scenario, Scenario::DryBrake | Scenario::WetBrake)
            && car.forward_speed() <= 0.85
        {
            summary.stop_distance_m.get_or_insert(car.pos.z - start_z);
        }
        emit(
            output,
            scenario,
            tick,
            DriveInput {
                profile: setup.profile,
                requested_steer: requested.steer,
                applied: input,
            },
            &car,
            &frame,
            sample,
            &feedback,
        )?;
    }
    eprintln!(
        "{} [{}]: {} ticks, max angle {:.1}°, final {:.1}° at {:.1} m/s, slip work {:.1} J, summed road heat increments {:.2} °C, links {}, banked {}, spins {}, initial grip {:?}, stop m {:?}",
        scenario.name(),
        setup.profile.name(),
        scenario.ticks(),
        summary.max_angle_rad.to_degrees(),
        summary.final_angle_rad.to_degrees(),
        summary.final_speed_mps,
        summary.work_j,
        summary.heat_c,
        summary.max_links,
        summary.banked_points,
        summary.spins,
        summary.first_contact_mu,
        summary.stop_distance_m,
    );
    if let Some(road) = &road {
        eprintln!(
            "camp-road: station {:.2}/{:.2} m, maximum centerline offset {:.2} m",
            summary.road_progress_m,
            road.length_m(),
            summary.road_max_offset_m
        );
    }
    Ok(summary)
}

fn handling_compare(relaxation_m: f32, output: &mut impl Write) -> Result<(), Box<dyn Error>> {
    writeln!(
        output,
        "scenario,profile,release_tick,settle_s,peak_yaw_rad_s,opposite_slip_deg,peak_steering_trim,links,banked,spins,exit_speed_mps,slip_work_j,initial_mu,travel_m,exit_16m_s,max_contact_y_m,edge_ticks,max_sink_m,max_rut_m,max_water_m,max_compression_m,max_impact_ns"
    )?;
    for scenario in Scenario::HANDLING {
        let profiles = match scenario {
            Scenario::CurbPass | Scenario::FirmCrawl | Scenario::MudCrawl => {
                &[DriverProfile::Stock][..]
            }
            _ => &[DriverProfile::Stock, DriverProfile::Countersteer],
        };
        for &profile in profiles {
            let summary = run(
                scenario,
                Setup {
                    relaxation_m,
                    profile,
                },
                &mut io::sink(),
            )?;
            let recovery = &summary.recovery;
            let metric = |value: Option<f32>| {
                value.map_or_else(String::new, |number| format!("{number:.5}"))
            };
            writeln!(
                output,
                "{},{},{},{},{:.5},{:.5},{:.5},{},{},{},{:.5},{:.4},{},{:.5},{},{:.5},{},{:.5},{:.5},{:.5},{:.5},{:.4}",
                scenario.name(),
                profile.name(),
                recovery
                    .release_tick
                    .map_or_else(String::new, |tick| tick.to_string()),
                metric(recovery.settle_s),
                recovery.peak_yaw_rad_s,
                recovery.opposite_angle_rad.to_degrees(),
                recovery.peak_trim,
                summary.max_links,
                summary.banked_points,
                summary.spins,
                summary.final_speed_mps,
                summary.work_j,
                metric(summary.first_contact_mu),
                summary.travel_m,
                metric(summary.trial_exit_s),
                summary.max_contact_y_m,
                summary.edge_ticks,
                summary.max_sink_m,
                summary.max_rut_m,
                summary.max_water_m,
                summary.max_compression_m,
                summary.max_impact_ns,
            )?;
        }
    }
    Ok(())
}

fn lab() -> Result<(), Box<dyn Error>> {
    let mut arguments = env::args().skip(1);
    let selected = arguments.next().unwrap_or_else(|| "all".into());
    if selected == "--help" || selected == "-h" {
        eprintln!(
            "mrsdaisy [all|handling-compare|freeze-thaw-compare|freeze-thaw-divergence|freeze-thaw-profile|guidance-compare|clean-roll|lateral-scrub|dry-brake|wet-brake|linked-drift|dry-linked-drift|wet-linked-drift|spin-recovery|curb-pass|firm-crawl|mud-crawl|camp-road|road-profile|road-mesh] [--relaxation-m LENGTH] [--profile stock|countersteer]\n\n\
             all writes the original six scenarios; handling-compare writes one summary row per trial and profile.\n\
             freeze-thaw-compare writes one braking summary per weather phase, stripe alignment, side and contact sampling mode.\n\
             freeze-thaw-divergence compares the first changed tick of two identical-input replays.\n\
             freeze-thaw-profile measures equal lengths of the native causal braking step.\n\
             guidance-compare runs Gaussian and proportional road guidance from held-out bend entries.\n\
             Individual scenarios write the full wheel trace."
        );
        return Ok(());
    }
    let mut setup = Setup::default();
    while let Some(option) = arguments.next() {
        let value = arguments
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        match option.as_str() {
            "--relaxation-m" => setup.relaxation_m = value.parse()?,
            "--profile" if selected.starts_with("freeze-thaw-") => {
                return Err("freeze-thaw experiments use neutral steering in every trial".into());
            }
            "--profile" if selected == "guidance-compare" => {
                return Err(
                    "guidance-compare uses the same driver input in each comparison".into(),
                );
            }
            "--profile" if selected != "handling-compare" => {
                setup.profile =
                    DriverProfile::parse(&value).ok_or("expected stock or countersteer")?;
            }
            "--profile" => return Err("handling-compare always runs both driving profiles".into()),
            _ => return Err(format!("unknown option {option}; use --help").into()),
        }
    }
    if !setup.relaxation_m.is_finite() || setup.relaxation_m < 0.0 {
        return Err("relaxation length must be finite and nonnegative".into());
    }
    let mut output = BufWriter::new(io::stdout().lock());
    match selected.as_str() {
        "handling-compare" => handling_compare(setup.relaxation_m, &mut output)?,
        "freeze-thaw-compare" => freeze_thaw::compare(setup.relaxation_m, &mut output)?,
        "freeze-thaw-divergence" => freeze_thaw::trace_divergence(setup.relaxation_m, &mut output)?,
        "freeze-thaw-profile" => freeze_thaw::profile(setup.relaxation_m, &mut output)?,
        "guidance-compare" => guidance::compare(setup.relaxation_m, &mut output)?,
        "road-profile" => CampRoad::default().write_stations(&mut output)?,
        "road-mesh" => CampRoad::default().write_mesh(&mut output)?,
        "all" => {
            writeln!(output, "{HEADER}")?;
            for scenario in Scenario::ALL {
                run(scenario, setup, &mut output)?;
            }
        }
        _ => {
            let scenario = Scenario::ALL
                .into_iter()
                .chain(Scenario::HANDLING)
                .chain([Scenario::CampRoad])
                .find(|scenario| scenario.name() == selected)
                .ok_or_else(|| format!("unknown scenario {selected}; use --help"))?;
            writeln!(output, "{HEADER}")?;
            run(scenario, setup, &mut output)?;
        }
    }
    output.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    match lab() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("mrsdaisy: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stock(scenario: Scenario) -> Summary {
        run(scenario, Setup::default(), &mut io::sink()).expect("valid stock trace")
    }

    #[test]
    fn stock_run_distinguishes_rolling_scrub_and_wet_braking() {
        let rolling = stock(Scenario::CleanRoll);
        let scrub = stock(Scenario::Scrub);
        assert!(scrub.work_j > 10.0 * rolling.work_j);
        assert!(scrub.heat_c > 10.0 * rolling.heat_c);

        let dry = stock(Scenario::DryBrake);
        let wet = stock(Scenario::WetBrake);
        assert!(wet.first_contact_mu.unwrap() < dry.first_contact_mu.unwrap());
        assert!(wet.stop_distance_m.unwrap() > dry.stop_distance_m.unwrap());
    }

    #[test]
    fn stock_run_banks_a_link_and_recovers_after_a_distinct_spin() {
        let linked = stock(Scenario::LinkedDrift);
        assert!(linked.max_links >= 1 && linked.banked_points > 0);
        assert_eq!(linked.spins, 0);

        let spin = stock(Scenario::SpinRecovery);
        assert_eq!(spin.spins, 1);
        assert_eq!(spin.banked_points, 0);
        assert!(spin.final_speed_mps > 6.0 && spin.final_angle_rad.abs().to_degrees() < 7.0);
    }

    #[test]
    fn bounded_countersteer_keeps_the_link_and_measures_a_cleaner_exit() {
        let baseline = stock(Scenario::LinkedDrift);
        let assisted = run(
            Scenario::LinkedDrift,
            Setup {
                profile: DriverProfile::Countersteer,
                ..Setup::default()
            },
            &mut io::sink(),
        )
        .expect("valid assisted trace");

        assert_eq!(
            assisted.recovery.release_tick,
            baseline.recovery.release_tick
        );
        assert!(assisted.recovery.peak_trim > 0.01 && assisted.recovery.peak_trim < 0.16);
        assert_eq!(assisted.max_links, baseline.max_links);
        assert_eq!(assisted.spins, 0);
        assert!(assisted.banked_points * 10 >= baseline.banked_points * 9);
        assert!(assisted.recovery.settle_s.unwrap() < baseline.recovery.settle_s.unwrap());
        assert!(assisted.recovery.opposite_angle_rad < baseline.recovery.opposite_angle_rad);
        assert!(assisted.final_speed_mps >= baseline.final_speed_mps - 0.2);
    }

    #[test]
    fn handling_surfaces_distinguish_wet_grip_curb_support_and_mud_stall() {
        let dry = stock(Scenario::DryLinkedDrift);
        let wet = stock(Scenario::WetLinkedDrift);
        assert_eq!(dry.max_water_m, 0.0);
        assert!(wet.max_water_m >= 0.001);
        assert!(wet.first_contact_mu.unwrap() < dry.first_contact_mu.unwrap());
        assert!(wet.final_speed_mps < dry.final_speed_mps);

        let curb = stock(Scenario::CurbPass);
        assert!(curb.edge_ticks > 0 && curb.travel_m > 12.0);
        assert!((curb.max_contact_y_m - CURB_HEIGHT_M).abs() < 0.002);
        assert!(curb.max_impact_ns < 100.0);

        let firm = stock(Scenario::FirmCrawl);
        let mud = stock(Scenario::MudCrawl);
        assert!(firm.trial_exit_s.is_some());
        assert!(mud.travel_m > 4.0 && mud.travel_m < firm.travel_m - 1.0);
        assert!(mud.max_sink_m > firm.max_sink_m + 0.1);
        assert!(mud.max_rut_m > firm.max_rut_m + 0.02);
    }

    #[test]
    fn camp_road_driver_stays_on_the_road_and_stops_near_the_end() {
        let drive = stock(Scenario::CampRoad);
        let road = CampRoad::default();
        assert!(drive.road_progress_m > road.length_m() - 5.0);
        assert!(drive.road_max_offset_m < 1.5 && drive.final_speed_mps < 1.0);
    }
}
