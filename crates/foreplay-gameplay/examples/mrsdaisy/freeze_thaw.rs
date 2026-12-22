//! Mirrored braking runs across one tire-width weathering strip.

use std::error::Error;
use std::io::Write;
use std::time::Instant;

use bevy_math::{Quat, Vec3};
use foreplay_core::causal_field::{
    ActiveTier, FieldCellCoord, GaussianKernel3, GaussianWaterDeposit, ResponseCardId, ResponseEnv,
    ResponsePalette, WaterDepositReceipt, WorldField, WorldFieldCell32,
};
use foreplay_gameplay::SIM_DT;
use foreplay_gameplay::surface::{
    CausalFootprintSampling, ContactKind, ContactPatch, SurfaceResponse, surface_cell_coord,
};
use foreplay_gameplay::testworld::TestWorld;
use foreplay_gameplay::vehicle::{Vehicle, VehicleArchetype, VehicleInput};

const CELL_M: f32 = 0.125;
const STRIPE_X: i32 = 7;
const TRACK_OFFSETS_M: [f32; 3] = [-0.09, 0.0, 0.12];
// The normal tire solver uses lateral support rays below 12 m/s.
const INITIAL_SPEED_MPS: f32 = 10.0;
const STOP_SPEED_MPS: f32 = 0.85;
const MAX_TICKS: u32 = 600;
const EARLY_YAW_TICK: u32 = 24;

#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
}

impl Side {
    fn name(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
        }
    }

    fn stripe_x(self) -> i32 {
        match self {
            Self::Left => STRIPE_X,
            Self::Right => -STRIPE_X - 1,
        }
    }

    fn vehicle_x(self, offset_m: f32) -> f32 {
        match self {
            Self::Left => offset_m,
            Self::Right => -offset_m,
        }
    }
}

fn seed_lane(side: Side) -> WorldField {
    let mut field = WorldField::new(CELL_M);
    let mut dry = WorldFieldCell32::with_card(ResponseCardId::Granite, 12.0);
    dry.set_moisture(0.0);
    dry.set_active_tier(ActiveTier::Dormant);
    let mut snow = WorldFieldCell32::with_card(ResponseCardId::PowderSnow, -3.0);
    snow.set_active_tier(ActiveTier::Hz30);
    for x in -24..24 {
        let cell = if x == side.stripe_x() { snow } else { dry };
        for z in -24..192 {
            field.set_cell(FieldCellCoord { x, y: 0, z }, cell);
        }
    }
    field
}

fn condition_lane(field: &mut WorldField, palette: &ResponsePalette, temperature_c: f32) {
    let weather = ResponseEnv {
        ambient_temp_c: temperature_c,
        humidity: 0.65,
        wind_speed_mps: 12.0,
        ..ResponseEnv::default()
    };
    for _ in 0..120 {
        field.step(0.15, palette, &weather);
    }
}

fn apply_film(field: &mut WorldField, side: Side) -> Option<WaterDepositReceipt> {
    let coord = FieldCellCoord {
        x: side.stripe_x(),
        y: 0,
        z: 12,
    };
    let receivers: Vec<_> = (-24..=48).map(|z| FieldCellCoord { z, ..coord }).collect();
    field.deposit_gaussian_water(
        GaussianWaterDeposit {
            center: field.cell_center(coord),
            sigma_m: Vec3::new(0.055, 0.06, 1.5),
            yaw_rad: 0.0,
            volume_m3: 0.006,
            max_depth_m: 0.025,
        },
        &receivers,
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct BrakeSummary {
    ticks: u32,
    stop_z_m: Option<f32>,
    final_speed_mps: f32,
    early_yaw_rad: f32,
    peak_yaw_rate_rad_s: f32,
    peak_yaw_accel_rad_s2: f32,
    first_mu: [f32; 4],
    reference_mu: [f32; 4],
    first_liquid: [f32; 4],
    first_cards: [u16; 4],
    first_support_points: [u8; 4],
    brake_work_j: f32,
    vehicle_digest: u64,
    field_digest: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct BrakeTrace {
    grip: [f32; 4],
    force: [Vec3; 4],
    vehicle_digest: u64,
    field_digest: u64,
}

/// Integrate the chosen Gaussian pressure envelope exactly across each grid cell of the
/// straight, flat test fixture. The envelope is separable in the wheel's aligned X/Z axes.
fn flat_reference_grip(
    patch: ContactPatch,
    width_m: f32,
    radius_m: f32,
    field: &WorldField,
    palette: &ResponsePalette,
) -> Option<f32> {
    let support_cosine = (1.0 - 0.055 / radius_m).max(0.0);
    let half_length_m = radius_m * (1.0 - support_cosine * support_cosine).sqrt().min(0.8);
    let half = Vec3::new(0.4 * width_m, 0.0, half_length_m);
    let kernel = GaussianKernel3::new(
        patch.center,
        Vec3::new(0.2 * width_m, 1.0, 0.4 * radius_m),
        Quat::IDENTITY,
    )?;
    let min = patch.center - half;
    let max = patch.center + half;
    let first = surface_cell_coord(field, min);
    let last = surface_cell_coord(field, max);
    let mut friction_integral = 0.0;
    let mut total = 0.0;
    for x in first.x..=last.x {
        let x0 = (x as f32 * field.cell_size_m).max(min.x);
        let x1 = ((x + 1) as f32 * field.cell_size_m).min(max.x);
        let width = kernel.segment_integral(
            Vec3::new(x0, patch.center.y, patch.center.z),
            Vec3::new(x1, patch.center.y, patch.center.z),
        )?;
        for z in first.z..=last.z {
            let z0 = (z as f32 * field.cell_size_m).max(min.z);
            let z1 = ((z + 1) as f32 * field.cell_size_m).min(max.z);
            let length = kernel.segment_integral(
                Vec3::new(patch.center.x, patch.center.y, z0),
                Vec3::new(patch.center.x, patch.center.y, z1),
            )?;
            let contribution = width * length;
            if contribution > 0.0 {
                let cell = field.get_cell(FieldCellCoord { x, y: first.y, z })?;
                let response = SurfaceResponse::evaluate_from_causal_cell(cell, palette, &patch);
                friction_integral += contribution * f64::from(response.mu_static);
                total += contribution;
            }
        }
    }
    (total > 0.0).then_some((friction_integral / total) as f32)
}

fn brake(
    side: Side,
    offset_m: f32,
    sampling: CausalFootprintSampling,
    baseline: &WorldField,
    palette: &ResponsePalette,
    relaxation_m: f32,
) -> Result<BrakeSummary, Box<dyn Error>> {
    brake_with_trace(
        side,
        offset_m,
        sampling,
        baseline,
        palette,
        relaxation_m,
        None,
    )
}

fn brake_with_trace(
    side: Side,
    offset_m: f32,
    sampling: CausalFootprintSampling,
    baseline: &WorldField,
    palette: &ResponsePalette,
    relaxation_m: f32,
    mut trace: Option<&mut Vec<BrakeTrace>>,
) -> Result<BrakeSummary, Box<dyn Error>> {
    let world = TestWorld::flat();
    let mut field = baseline.clone();
    let mut car = prepare_car(&world, side, offset_m, sampling, relaxation_m);
    let start_z = car.pos.z;
    let prior_loads = car.wheels.each_ref().map(|wheel| wheel.load);
    let input = VehicleInput {
        brake: 1.0,
        ..VehicleInput::default()
    };
    let mut summary = BrakeSummary::default();
    let mut previous_yaw_rate = 0.0;
    for tick in 1..=MAX_TICKS {
        car.step_120hz_causal(&input, &world, &mut field, palette);
        if !car.pos.is_finite() || !car.vel.is_finite() || !car.ang.is_finite() {
            return Err(
                format!("freeze-thaw-compare produced an invalid state at tick {tick}").into(),
            );
        }
        summary.ticks = tick;
        if tick == 1 {
            for (index, wheel) in car.wheels.iter().enumerate() {
                let response = wheel.causal_response.ok_or("unseeded first tire contact")?;
                summary.first_mu[index] = response.mu_static;
                let patch = ContactPatch {
                    center: wheel.contact_point,
                    normal: wheel.normal,
                    area_m2: car.spec.wheel_width_m * car.spec.wheel_radius_m * 0.65,
                    load_n: prior_loads[index],
                    velocity: Vec3::Z * INITIAL_SPEED_MPS,
                    kind: ContactKind::Tire,
                };
                summary.reference_mu[index] = flat_reference_grip(
                    patch,
                    car.spec.wheel_width_m,
                    car.spec.wheel_radius_m,
                    baseline,
                    palette,
                )
                .ok_or("missing cells under reference footprint")?;
                summary.first_liquid[index] = response.liquid_fraction;
                summary.first_cards[index] = response.card_id;
                summary.first_support_points[index] = wheel.contacts;
            }
        }
        if tick == EARLY_YAW_TICK {
            summary.early_yaw_rad = car.yaw();
        }
        summary.peak_yaw_rate_rad_s = summary.peak_yaw_rate_rad_s.max(car.ang.y.abs());
        let yaw_accel = (car.ang.y - previous_yaw_rate).abs() / SIM_DT;
        summary.peak_yaw_accel_rad_s2 = summary.peak_yaw_accel_rad_s2.max(yaw_accel);
        previous_yaw_rate = car.ang.y;
        summary.brake_work_j += car
            .wheel_contact_telemetry()
            .iter()
            .flatten()
            .map(|sample| sample.slip_work_j)
            .sum::<f32>();
        if let Some(trace) = trace.as_deref_mut() {
            trace.push(BrakeTrace {
                grip: car
                    .wheels
                    .each_ref()
                    .map(|wheel| wheel.response.mu_static_long),
                force: car
                    .wheel_contact_telemetry()
                    .map(|contact| contact.map_or(Vec3::ZERO, |sample| sample.tire_force_n)),
                vehicle_digest: car.digest(),
                field_digest: field.digest_fnv1a(),
            });
        }
        summary.final_speed_mps = car.vel.length();
        if summary.final_speed_mps < STOP_SPEED_MPS {
            summary.stop_z_m = Some(car.pos.z - start_z);
            break;
        }
    }
    summary.vehicle_digest = car.digest();
    summary.field_digest = field.digest_fnv1a();
    Ok(summary)
}

fn prepare_car(
    world: &TestWorld,
    side: Side,
    offset_m: f32,
    sampling: CausalFootprintSampling,
    relaxation_m: f32,
) -> Vehicle {
    let start = Vec3::new(side.vehicle_x(offset_m), 0.0, 0.0);
    let mut car = Vehicle::new(VehicleArchetype::VanguardMuscle, start, 0.0, world);
    car.occupied = true;
    car.set_lateral_relaxation_length_m(relaxation_m);
    car.set_causal_footprint_sampling(sampling);
    for _ in 0..180 {
        car.step_120hz(&VehicleInput::default(), world);
    }
    car.vel = Vec3::Z * INITIAL_SPEED_MPS;
    car.ang = Vec3::ZERO;
    for wheel in &mut car.wheels {
        wheel.omega = INITIAL_SPEED_MPS / car.spec.wheel_radius_m;
    }
    car
}

pub(super) fn profile(relaxation_m: f32, output: &mut impl Write) -> Result<(), Box<dyn Error>> {
    const BLOCKS: usize = 9;
    const WARMUP_TICKS: usize = 12;
    const MEASURED_TICKS: usize = 72;
    let modes = [
        ("center", CausalFootprintSampling::Center),
        ("uniform", CausalFootprintSampling::Uniform),
        ("gaussian", CausalFootprintSampling::Gaussian),
    ];
    let side = Side::Left;
    let palette = ResponsePalette::curated_default();
    let mut baseline = seed_lane(side);
    condition_lane(&mut baseline, &palette, 15.0);
    let world = TestWorld::flat();
    let input = VehicleInput {
        brake: 1.0,
        ..VehicleInput::default()
    };
    let mut durations = modes.map(|_| Vec::with_capacity(BLOCKS * MEASURED_TICKS));
    let mut digests = modes.map(|_| None);
    for block in 0..BLOCKS {
        // Rotate the ordering so every mode runs equally often in each slot.
        for slot in 0..modes.len() {
            let index = (block + slot) % modes.len();
            let mut field = baseline.clone();
            let mut car = prepare_car(&world, side, 0.0, modes[index].1, relaxation_m);
            for _ in 0..WARMUP_TICKS {
                car.step_120hz_causal(&input, &world, &mut field, &palette);
            }
            for _ in 0..MEASURED_TICKS {
                let start = Instant::now();
                car.step_120hz_causal(&input, &world, &mut field, &palette);
                durations[index].push(start.elapsed().as_nanos());
            }
            let digest = (car.digest(), field.digest_fnv1a());
            if *digests[index].get_or_insert(digest) != digest {
                return Err(format!("profile replay changed state for {}", modes[index].0).into());
            }
        }
    }
    writeln!(
        output,
        "sampling,ticks,p50_us,p95_us,p99_us,vehicle_digest,field_digest"
    )?;
    for (index, (name, _)) in modes.into_iter().enumerate() {
        let samples = &mut durations[index];
        samples.sort_unstable();
        let percentile =
            |rank: usize| samples[(rank * samples.len()).div_ceil(100) - 1] as f64 / 1000.0;
        let (vehicle, field) = digests[index].ok_or("profile did not run")?;
        writeln!(
            output,
            "{name},{},{:.3},{:.3},{:.3},{vehicle:016x},{field:016x}",
            samples.len(),
            percentile(50),
            percentile(95),
            percentile(99)
        )?;
    }
    Ok(())
}

pub(super) fn trace_divergence(
    relaxation_m: f32,
    output: &mut impl Write,
) -> Result<(), Box<dyn Error>> {
    let palette = ResponsePalette::curated_default();
    let side = Side::Left;
    let mut thaw = seed_lane(side);
    condition_lane(&mut thaw, &palette, 15.0);
    let mut traces = [Vec::new(), Vec::new()];
    for (mode, trace) in [
        CausalFootprintSampling::Center,
        CausalFootprintSampling::Gaussian,
    ]
    .into_iter()
    .zip(&mut traces)
    {
        brake_with_trace(side, 0.0, mode, &thaw, &palette, relaxation_m, Some(trace))?;
    }
    writeln!(
        output,
        "tick,wheel,center_mu,gaussian_mu,center_force_z_n,gaussian_force_z_n,center_vehicle,gaussian_vehicle,center_field,gaussian_field"
    )?;
    if let Some((index, (a, b))) = traces[0]
        .iter()
        .zip(&traces[1])
        .enumerate()
        .find(|(_, (a, b))| a != b)
    {
        for wheel in 0..4 {
            if a.grip[wheel] != b.grip[wheel] || a.force[wheel] != b.force[wheel] {
                writeln!(
                    output,
                    "{},{}, {:.6}, {:.6}, {:.6}, {:.6},{:016x},{:016x},{:016x},{:016x}",
                    index + 1,
                    wheel,
                    a.grip[wheel],
                    b.grip[wheel],
                    a.force[wheel].z,
                    b.force[wheel].z,
                    a.vehicle_digest,
                    b.vehicle_digest,
                    a.field_digest,
                    b.field_digest
                )?;
            }
        }
    }
    Ok(())
}

pub(super) fn compare(relaxation_m: f32, output: &mut impl Write) -> Result<(), Box<dyn Error>> {
    let palette = ResponsePalette::curated_default();
    writeln!(
        output,
        "phase,side,track_offset_m,sampling,ticks,stop_z_m,final_speed_mps,early_yaw_rad,peak_yaw_rate_rad_s,peak_yaw_accel_rad_s2,first_mu_fl,first_mu_fr,first_mu_rl,first_mu_rr,first_liquid_fl,first_liquid_fr,first_liquid_rl,first_liquid_rr,first_card_fl,first_card_fr,first_card_rl,first_card_rr,first_support_fl,first_support_fr,first_support_rl,first_support_rr,brake_work_j,film_deposited_m3,film_remaining_m3,weather_digest,vehicle_digest,field_digest,reference_mu_fl,reference_mu_fr,reference_mu_rl,reference_mu_rr"
    )?;
    for side in [Side::Left, Side::Right] {
        let mut field = seed_lane(side);
        for (phase, temperature_c, add_film) in [
            ("snow", None, false),
            ("thaw", Some(15.0), false),
            ("thaw-film", None, true),
            ("refreeze", Some(-18.0), false),
        ] {
            if let Some(temperature_c) = temperature_c {
                condition_lane(&mut field, &palette, temperature_c);
            }
            // Film is a separate experiment on the thaw snapshot. Refreeze starts from thaw.
            let (mut baseline, mut film) = (field.clone(), WaterDepositReceipt::default());
            if add_film {
                film = apply_film(&mut baseline, side).ok_or("invalid test film")?;
            }
            let weather_digest = baseline.digest_fnv1a();
            for offset_m in TRACK_OFFSETS_M {
                for (name, sampling) in [
                    ("center", CausalFootprintSampling::Center),
                    ("uniform", CausalFootprintSampling::Uniform),
                    ("gaussian", CausalFootprintSampling::Gaussian),
                ] {
                    let summary =
                        brake(side, offset_m, sampling, &baseline, &palette, relaxation_m)?;
                    write!(
                        output,
                        "{phase},{},{offset_m:.3},{name},{},",
                        side.name(),
                        summary.ticks
                    )?;
                    if let Some(stop_z_m) = summary.stop_z_m {
                        write!(output, "{stop_z_m:.6}")?;
                    }
                    write!(
                        output,
                        ",{:.6},{:.6},{:.6},{:.6}",
                        summary.final_speed_mps,
                        summary.early_yaw_rad,
                        summary.peak_yaw_rate_rad_s,
                        summary.peak_yaw_accel_rad_s2
                    )?;
                    for value in summary.first_mu.into_iter().chain(summary.first_liquid) {
                        write!(output, ",{value:.6}")?;
                    }
                    for card in summary.first_cards {
                        write!(output, ",{card}")?;
                    }
                    for support_points in summary.first_support_points {
                        write!(output, ",{support_points}")?;
                    }
                    write!(
                        output,
                        ",{:.4},{:.9},{:.9},{weather_digest:016x},{:016x},{:016x}",
                        summary.brake_work_j,
                        film.deposited_m3,
                        film.remaining_m3,
                        summary.vehicle_digest,
                        summary.field_digest
                    )?;
                    for value in summary.reference_mu {
                        write!(output, ",{value:.6}")?;
                    }
                    writeln!(output)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_thaws_and_refreezes_in_place() {
        let palette = ResponsePalette::curated_default();
        let side = Side::Left;
        let mut field = seed_lane(side);
        let coord = FieldCellCoord {
            x: side.stripe_x(),
            y: 0,
            z: 0,
        };
        let snow = *field.get_cell(coord).unwrap();
        assert_eq!(
            snow.response_palette_id(),
            ResponseCardId::PowderSnow.as_u16()
        );
        condition_lane(&mut field, &palette, 15.0);
        let thaw = *field.get_cell(coord).unwrap();
        assert_eq!(
            thaw.response_palette_id(),
            ResponseCardId::WetSlush.as_u16()
        );
        assert!(thaw.liquid_fraction() > 0.30, "{thaw:?}");
        let mut filmed = field.clone();
        let film = apply_film(&mut filmed, side).unwrap();
        assert!(film.changed_cells > 0 && film.deposited_m3 > 0.0059);
        assert!((film.deposited_m3 + film.remaining_m3 - 0.006).abs() < 1e-10);
        let filmed_run = brake(
            side,
            0.0,
            CausalFootprintSampling::Center,
            &filmed,
            &palette,
            0.0,
        )
        .unwrap();
        let thaw_run = brake(
            side,
            0.0,
            CausalFootprintSampling::Center,
            &field,
            &palette,
            0.0,
        )
        .unwrap();
        assert!(filmed_run.first_mu[0] < thaw_run.first_mu[0]);
        condition_lane(&mut field, &palette, -18.0);
        let crust = *field.get_cell(coord).unwrap();
        assert!(crust.temperature_c() < -0.5 && crust.liquid_fraction() < thaw.liquid_fraction());
        assert!(crust.compaction() > thaw.compaction());
    }

    #[test]
    fn mirrored_braking_replays_and_uses_the_stripe_edge() {
        let palette = ResponsePalette::curated_default();
        let left = seed_lane(Side::Left);
        let right = seed_lane(Side::Right);
        let sample =
            |side, field, sampling| brake(side, 0.0, sampling, field, &palette, 0.0).unwrap();
        let center = sample(Side::Left, &left, CausalFootprintSampling::Center);
        let gaussian = sample(Side::Left, &left, CausalFootprintSampling::Gaussian);
        let mirrored = sample(Side::Right, &right, CausalFootprintSampling::Gaussian);
        assert_eq!(
            gaussian,
            sample(Side::Left, &left, CausalFootprintSampling::Gaussian)
        );
        assert!(center.stop_z_m.is_some() && gaussian.stop_z_m.is_some());
        assert!(gaussian.first_mu[0] > center.first_mu[0]);
        assert!(gaussian.early_yaw_rad * mirrored.early_yaw_rad < 0.0);
        assert!((gaussian.early_yaw_rad + mirrored.early_yaw_rad).abs() < 0.003);
    }
}
