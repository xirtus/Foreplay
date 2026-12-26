use super::encounter::{Hold, steer_to, stop};
use super::{ENCOUNTER_STATION, Kotor, KotorStreet, ONCOMING, PLAYER, POCKET_STATION, PlayInput};
use crate::launch::LaunchOptions;
use crate::play::Game;
use crate::render::Renderer;
use bevy_math::Vec2;
use foreplay_gameplay::{SIM_DT, Vehicle, VehicleEvent, VehicleInput};
use serde::Serialize;

const STOP_STATION: f32 = ENCOUNTER_STATION - 2.0;
const REJOIN_STATION: f32 = ENCOUNTER_STATION + 7.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Approach,
    Settle,
    Back,
    Hold,
    Rejoin,
    Done,
}

#[derive(Debug, PartialEq, Serialize)]
pub(super) struct Receipt {
    seconds: f32,
    stop_station: f32,
    refuge_station: f32,
    reverse_m: f32,
    pocket_offset: f32,
    minimum_center_gap_m: f32,
    minimum_fitted_envelope_gap_m: f32,
    peak_wheel_travel_mm: [f32; 4],
    impact_over_1kn: u32,
    wet_contact_ticks: u32,
    digest: [u64; 2],
}

fn step_intent(phase: &mut Phase, game: &Kotor, s: f32, off: f32) -> (VehicleInput, bool) {
    let car: &Vehicle = &game.garage.cars[PLAYER];
    let refuge = game.encounter.refuge;
    match phase {
        Phase::Approach if s > STOP_STATION - 0.65 => *phase = Phase::Settle,
        Phase::Settle if car.vel.length() < 0.32 && game.encounter.phase == Hold::Waiting => {
            *phase = Phase::Back;
        }
        Phase::Back if s < refuge + 1.3 && off < -1.75 => *phase = Phase::Hold,
        Phase::Hold if game.encounter.phase == Hold::Clear => *phase = Phase::Rejoin,
        Phase::Rejoin if s >= REJOIN_STATION => *phase = Phase::Done,
        _ => {}
    }
    let control = match phase {
        Phase::Approach => {
            let target = game.street.point((s + 4.0).min(STOP_STATION + 1.0), 0.0);
            let speed = ((STOP_STATION - s) * 0.55).clamp(0.75, 3.4);
            steer_to(car, target, speed, false)
        }
        Phase::Back => {
            let station = (s - 4.1).max(refuge - 1.9);
            let x = ((refuge + 10.0 - station) / 7.5).clamp(0.0, 1.0);
            let offset = -2.25 * x * x * (3.0 - 2.0 * x);
            steer_to(car, game.street.point(station, offset), 1.4, true)
        }
        Phase::Rejoin => {
            let station = s + 4.5;
            let x = ((refuge + 7.5 - station) / 7.0).clamp(0.0, 1.0);
            let van_margin = if refuge != POCKET_STATION {
                0.52 * (1.0 - ((station - POCKET_STATION).abs() - 4.0).max(0.0) / 6.0)
                    .clamp(0.0, 1.0)
            } else {
                0.0
            };
            steer_to(
                car,
                game.street.point(station, van_margin - 2.0 * x),
                2.5,
                false,
            )
        }
        Phase::Settle | Phase::Hold | Phase::Done => stop(car),
    };
    (control, matches!(phase, Phase::Back | Phase::Rejoin))
}

fn run_once(
    spawn: &str,
    shoot: impl FnMut(&mut Kotor, &str, f32, bool) -> Result<(), String>,
) -> Result<Receipt, String> {
    record(spawn, shoot, |_, _| Ok(()))
}

pub(super) fn record(
    spawn: &str,
    mut shoot: impl FnMut(&mut Kotor, &str, f32, bool) -> Result<(), String>,
    mut tick_frame: impl FnMut(&mut Kotor, u32) -> Result<(), String>,
) -> Result<Receipt, String> {
    let mut game = Kotor::new(KotorStreet::default(), spawn)?;
    let mut phase = Phase::default();
    let mut receipt = Receipt {
        seconds: 0.0,
        stop_station: f32::NAN,
        refuge_station: 0.0,
        reverse_m: 0.0,
        pocket_offset: 0.0,
        minimum_center_gap_m: f32::MAX,
        minimum_fitted_envelope_gap_m: f32::MAX,
        peak_wheel_travel_mm: [0.0; 4],
        impact_over_1kn: 0,
        wet_contact_ticks: 0,
        digest: [0; 2],
    };
    let mut close_pass = false;
    shoot(&mut game, "01-approach", 0.0, true)?;
    for tick in 1..=14_400 {
        let car = &game.garage.cars[PLAYER];
        let (s, off) = game.street.locate(car.pos.x, car.pos.z);
        let previous = phase;
        let (control, chase) = step_intent(&mut phase, &game, s, off);
        if phase == Phase::Back && previous != phase {
            receipt.stop_station = s;
            receipt.refuge_station = game.encounter.refuge;
        }
        if matches!(phase, Phase::Back | Phase::Hold) {
            receipt.reverse_m = receipt.reverse_m.max(receipt.stop_station - s);
            receipt.pocket_offset = receipt.pocket_offset.min(off);
        }
        let t = tick as f32 * SIM_DT;
        game.step_120hz(
            &PlayInput {
                mv: Vec2::new(control.steer, control.throttle - control.brake),
                jump: control.handbrake,
                toggle_view: game.first_person == chase,
                ..Default::default()
            },
            t,
        );
        let car = &game.garage.cars[PLAYER];
        let other = &game.garage.cars[ONCOMING];
        receipt.minimum_center_gap_m = receipt
            .minimum_center_gap_m
            .min(Vec2::new(car.pos.x - other.pos.x, car.pos.z - other.pos.z).length());
        let van = &game.garage.cars[super::VAN];
        for (a, b) in [(car, other), (car, van), (other, van)] {
            receipt.minimum_fitted_envelope_gap_m = receipt
                .minimum_fitted_envelope_gap_m
                .min(envelope_gap(a, b));
        }
        for c in [car, other] {
            receipt.impact_over_1kn += c
                .events()
                .iter()
                .filter(|e| matches!(e, VehicleEvent::Impact { impulse, .. } if *impulse > 1000.0))
                .count() as u32;
        }
        for (peak, wheel) in receipt.peak_wheel_travel_mm.iter_mut().zip(car.wheels) {
            *peak = peak.max(1000.0 * wheel.compression);
        }
        receipt.wet_contact_ticks += u32::from(
            car.wheels
                .iter()
                .any(|w| w.contact && w.response.moisture > 0.05),
        );
        tick_frame(&mut game, tick)?;
        let passing_now = !close_pass
            && phase == Phase::Hold
            && game.encounter.phase == Hold::Passing
            && receipt.minimum_center_gap_m <= 3.25;
        if passing_now {
            close_pass = true;
            shoot(&mut game, "04-close-pass", t, true)?;
        }
        if phase != previous {
            match phase {
                Phase::Back => shoot(&mut game, "02-oncoming-holds", t, true)?,
                Phase::Hold => shoot(&mut game, "03-in-the-driveway", t, false)?,
                Phase::Done => shoot(&mut game, "05-rejoin", t, false)?,
                _ => {}
            }
        }
        if phase == Phase::Done {
            let car = &game.garage.cars[PLAYER];
            let other = &game.garage.cars[ONCOMING];
            receipt.seconds = t;
            receipt.digest = [car.digest(), other.digest()];
            return Ok(receipt);
        }
    }
    let car = &game.garage.cars[PLAYER];
    let other = &game.garage.cars[ONCOMING];
    Err(format!(
        "Kotor replay timed out at {phase:?} / {:?}. Car s,offset={:?} yaw={:.2} speed={:.2}; opposing s,offset={:?}; van s,offset={:?}; receipt={receipt:?}",
        game.encounter.phase,
        game.street.locate(car.pos.x, car.pos.z),
        car.yaw(),
        car.forward_speed(),
        game.street.locate(other.pos.x, other.pos.z),
        game.street
            .locate(game.garage.cars[2].pos.x, game.garage.cars[2].pos.z),
    ))
}

/// Separating-axis gap of the fitted horizontal boxes. A positive
/// value bounds clearance from below, including the fitted mirror width.
fn envelope_gap(a: &Vehicle, b: &Vehicle) -> f32 {
    let axes = |car: &Vehicle| {
        let f = car.forward();
        let forward = Vec2::new(f.x, f.z).normalize_or(Vec2::Y);
        (Vec2::new(-forward.y, forward.x), forward)
    };
    let (a_right, a_forward) = axes(a);
    let (b_right, b_forward) = axes(b);
    let delta = Vec2::new(a.pos.x - b.pos.x, a.pos.z - b.pos.z);
    [a_right, a_forward, b_right, b_forward]
        .into_iter()
        .map(|axis| {
            let reach = |car: &Vehicle, right: Vec2, forward: Vec2| {
                (axis.dot(right)).abs() * car.spec.half_extents[0]
                    + (axis.dot(forward)).abs() * car.spec.half_extents[2]
            };
            axis.dot(delta).abs() - reach(a, a_right, a_forward) - reach(b, b_right, b_forward)
        })
        .fold(f32::NEG_INFINITY, f32::max)
}

pub(super) fn verify(options: &LaunchOptions) -> Result<(), String> {
    let first = run_once("driver", |_, _, _, _| Ok(()))?;
    let second = run_once("driver", |_, _, _, _| Ok(()))?;
    if first != second {
        return Err(format!("Kotor replay diverged: {first:?} / {second:?}"));
    }
    if first.reverse_m < 9.0
        || first.pocket_offset >= -1.75
        || first.minimum_fitted_envelope_gap_m <= 0.0
        || first.impact_over_1kn != 0
        || first.wet_contact_ticks == 0
    {
        return Err(format!(
            "Kotor reverse-and-pass acceptance failed: {first:?}"
        ));
    }
    let backup = run_once("blocked-driveway", |_, _, _, _| Ok(()))?;
    if first.refuge_station != POCKET_STATION
        || backup.refuge_station != crate::kotor_street::SECOND_POCKET_STATION
        || backup.reverse_m <= first.reverse_m + 20.0
        || backup.minimum_fitted_envelope_gap_m <= 0.0
        || backup.impact_over_1kn != 0
    {
        return Err(format!(
            "Kotor occupied-driveway acceptance failed: {backup:?}"
        ));
    }
    let receipt_json = serde_json::to_string_pretty(&serde_json::json!({
        "primary": first, "parked_van_in_driveway": backup,
    }))
    .map_err(|e| e.to_string())?;
    if let Some(dir) = &options.capture {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let scene = crate::kotor_scene::build(&KotorStreet::default());
        let mut renderer = Renderer::new(&scene).map_err(|e| format!("Kotor renderer: {e:?}"))?;
        renderer.live_ocean = false;
        let mut prepared = false;
        let captured = run_once("driver", |game, name, t, first_person| {
            if !prepared {
                renderer.prepare_overlays(&mut game.overlays());
                prepared = true;
            }
            let previous = game.first_person;
            game.first_person = first_person;
            let frame = game.frame(0.0, t);
            game.first_person = previous;
            let image = renderer.render_play_image(
                &frame,
                &mut game.overlays(),
                options.width.unwrap_or(960),
                options.height.unwrap_or(540),
                options.render_scale,
            );
            let path = dir.join(format!("{name}.png"));
            image
                .save(&path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            eprintln!("[kotor] shot {} at {t:.2}s", path.display());
            Ok(())
        })?;
        if captured != first {
            return Err(format!(
                "Kotor captured replay diverged: {captured:?} / {first:?}"
            ));
        }
        std::fs::write(dir.join("receipt.json"), &receipt_json).map_err(|e| e.to_string())?;
    }
    println!("{receipt_json}");
    Ok(())
}
