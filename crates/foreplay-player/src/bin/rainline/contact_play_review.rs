// SPDX-License-Identifier: MPL-2.0
//! Repeatable controls and evidence for the windowed 601 player-save check.

use crate::rainline::{
    View,
    contact_trail::{
        drainage::DrainageCheckpoint,
        drive::{DriveSession, Route, SUPPORT_ID, base_height, controls},
    },
};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_gameplay::VehicleInput;
use foreplay_terrain::contact_trail::{
    ContactTrail, ContactTrailCheckpoint, TrailMaterial, TrailSample, window::TrailWindow,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    fs,
    path::{Path, PathBuf},
    process,
};

const FOCUS_HALF_M: f32 = 10.0;
const WINDOW_TEXELS: usize = 256;
const STOP_MPS: f32 = 0.14;
const WET_CONTACT_M: f32 = 0.0015;

pub(crate) enum ReviewAction {
    Continue,
    Capture { name: &'static str, view: View },
    CaptureAndQuit { name: &'static str, view: View },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Mark,
    WaitForRain,
    Depart,
    ParkAway,
    Return,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Witness {
    xz_m: [f32; 2],
    forward_xz: [f32; 2],
}

#[derive(Serialize, Deserialize)]
struct QuitReceipt {
    process_id: u32,
    witness: Witness,
    parked_pos_m: [f32; 3],
    parked_rotation: [f32; 4],
    distance_outside_focus_m: f32,
    stored_cells: usize,
    surface: SurfaceReading,
    neptune_rain_step: serde_json::Value,
    ticks: u32,
}

#[derive(Serialize, Deserialize)]
struct SurfaceReading {
    rut_m: f32,
    shear: f32,
    pigment: f32,
    retained_water_m: f32,
}

impl From<TrailSample> for SurfaceReading {
    fn from(sample: TrailSample) -> Self {
        Self {
            rut_m: sample.depth_m,
            shear: sample.shear,
            pigment: sample.pigment,
            retained_water_m: sample.water_depth_m,
        }
    }
}

#[derive(Serialize)]
struct ResumeReceipt {
    process_id: u32,
    prior_process_id: u32,
    parked_position_error_m: f32,
    parked_rotation_error_rad: f32,
    matching_projection_texels: usize,
    restored_cells: usize,
    surface: SurfaceReading,
}

#[derive(Serialize)]
struct ReturnReceipt {
    process_id: u32,
    ticks: u32,
    return_pos_m: [f32; 3],
    wet_loaded_contacts: usize,
    wet_contact_min_dynamic_mu: f32,
    witness_grip_multiplier: f32,
    witness_surface: SurfaceReading,
}

pub(crate) struct Review {
    output: PathBuf,
    route: Route,
    stage: Stage,
    stage_ticks: u32,
    ticks: u32,
    skid_remaining: u32,
    skid_started: bool,
    witness: Option<Witness>,
    quit: Option<QuitReceipt>,
    wet_contacts: usize,
    min_wet_mu: f32,
    wheel_trace: String,
}

impl Review {
    pub(crate) fn output(&self) -> &Path {
        &self.output
    }

    pub(crate) fn new(phase: &str, output: &Path) -> Result<Self, String> {
        fs::create_dir_all(output).map_err(|error| error.to_string())?;
        let (stage, quit) = match phase {
            "record" => (Stage::Mark, None),
            "reload" => (
                Stage::Return,
                Some(read_json::<QuitReceipt>(output, "quit.json")?),
            ),
            _ => return Err("contact play review expects phase record or reload".into()),
        };
        let witness = quit.as_ref().map(|receipt| receipt.witness);
        Ok(Self {
            output: output.to_owned(),
            route: Route::new()?,
            stage,
            stage_ticks: 0,
            ticks: 0,
            skid_remaining: 0,
            skid_started: false,
            witness,
            quit,
            wet_contacts: 0,
            min_wet_mu: f32::INFINITY,
            wheel_trace: String::from(
                "phase,tick,wheel,x_m,y_m,z_m,load_n,tire_force_n,slip_work_j,depth_m,shear,water_m,mu_dynamic\n",
            ),
        })
    }

    pub(crate) fn on_resume(
        &mut self,
        session: &DriveSession,
    ) -> Result<Option<ReviewAction>, String> {
        let Some(quit) = &self.quit else {
            if session.trail().cell_count() != 0 {
                return Err("contact play review record phase requires an empty save slot".into());
            }
            let camera = self.reference_witness(10.6).view();
            return Ok(Some(ReviewAction::Capture {
                name: "clean-terrace",
                view: camera,
            }));
        };
        let checkpoint: ContactTrailCheckpoint = read_json(&self.output, "expected-trail.json")?;
        if quit.process_id == process::id() || session.trail().checkpoint() != checkpoint {
            return Err(
                "player restart did not restore the exact prior process contact trail".into(),
            );
        }
        let expected_water: DrainageCheckpoint = read_json(&self.output, "expected-neptune.json")?;
        if expected_water != session.drainage().checkpoint() {
            return Err("player restart did not restore the Neptune drainage state".into());
        }
        let before = ContactTrail::restore(checkpoint).map_err(|error| error.to_string())?;
        let position_error = session
            .vehicle()
            .pos
            .distance(Vec3::from_array(quit.parked_pos_m));
        let rotation_error = session
            .vehicle()
            .rot
            .angle_between(bevy_math::Quat::from_array(quit.parked_rotation));
        if position_error > 0.002 || rotation_error > 0.002 || !rotation_error.is_finite() {
            return Err(format!(
                "601 resume pose differs by {position_error:.5} m and {rotation_error:.5} rad"
            ));
        }
        let mut before_window =
            TrailWindow::new(&before, SUPPORT_ID, FOCUS_HALF_M * 2.0, WINDOW_TEXELS)?;
        let mut after_window = TrailWindow::new(
            session.trail(),
            SUPPORT_ID,
            FOCUS_HALF_M * 2.0,
            WINDOW_TEXELS,
        )?;
        before_window.recenter(quit.witness.xz_m)?;
        after_window.recenter(session.vehicle().pos.xz().to_array())?;
        after_window.recenter(quit.witness.xz_m)?;
        if before_window.pixels() != after_window.pixels() {
            return Err("reopened player slot rebuilt a different trail projection".into());
        }
        write_json(
            &self.output,
            "resume.json",
            &ResumeReceipt {
                process_id: process::id(),
                prior_process_id: quit.process_id,
                parked_position_error_m: position_error,
                parked_rotation_error_rad: rotation_error,
                matching_projection_texels: after_window.pixels().len(),
                restored_cells: session.trail().cell_count(),
                surface: session.trail().sample(SUPPORT_ID, quit.witness.xz_m).into(),
            },
        )?;
        Ok(Some(ReviewAction::Capture {
            name: "after-reload-ruts",
            view: quit.witness.view(),
        }))
    }

    pub(crate) fn input(&mut self, session: &DriveSession) -> VehicleInput {
        let car = session.vehicle();
        let (station, _) = self.route.nearest(car.pos.xz());
        match self.stage {
            Stage::Mark => {
                if !self.skid_started && station > 9.5 {
                    self.skid_started = true;
                    self.skid_remaining = 40;
                }
                let input = self.forward_input(session, station, self.skid_remaining > 0);
                self.skid_remaining = self.skid_remaining.saturating_sub(1);
                input
            }
            Stage::WaitForRain => park(false),
            Stage::Depart => {
                let mut input = controls(car, &self.route, station, true, false);
                if self
                    .witness
                    .is_some_and(|witness| witness.distance_from(car.pos) > 8.25)
                {
                    let speed = -car.forward_speed();
                    input.brake = ((1.05 - speed) * 0.5).clamp(0.0, 0.4);
                    input.throttle = ((speed - 1.25) * 0.50).clamp(0.0, 0.50);
                }
                input
            }
            Stage::ParkAway => park(car.gear < 0),
            Stage::Return => self.forward_input(session, station, false),
        }
    }

    fn forward_input(&self, session: &DriveSession, station: f32, skid: bool) -> VehicleInput {
        let car = session.vehicle();
        let mut input = controls(car, &self.route, station, false, skid);
        if station < 5.0 && car.forward_speed() < 2.6 {
            input.throttle = 1.0;
            input.brake = 0.0;
        }
        input
    }

    pub(crate) fn after_tick(
        &mut self,
        session: &mut DriveSession,
    ) -> Result<ReviewAction, String> {
        self.ticks += 1;
        self.stage_ticks += 1;
        let label = match self.stage {
            Stage::Mark => "mark",
            Stage::WaitForRain => "rain",
            Stage::Depart => "leave",
            Stage::ParkAway => "park",
            Stage::Return => "return",
        };
        session.trace(label, self.ticks as usize, &mut self.wheel_trace);
        let car = session.vehicle();
        let (station, off) = self.route.nearest(car.pos.xz());
        if self.stage_ticks > 4_800 || off > 2.4 || !car.pos.is_finite() {
            if let Err(error) =
                fs::write(self.output.join("wheel-diagnostic.csv"), &self.wheel_trace)
            {
                eprintln!("Could not write Rainline wheel diagnostics: {error}");
            }
            return Err(format!(
                "601 {:?} at tick {}: station {station:.2} m, {off:.2} m off, pos {:?}, speed {:.2} m/s, gear {}, {} trail cells, {} wet return contacts",
                self.stage,
                self.ticks,
                car.pos,
                car.forward_speed(),
                car.gear,
                session.trail().cell_count(),
                self.wet_contacts,
            ));
        }
        match self.stage {
            Stage::Mark if station >= 12.08 && self.skid_started => {
                if session.trail().cell_count() == 0 {
                    return Err("live 601 reached the upper terrace without writing tracks".into());
                }
                self.enter(Stage::WaitForRain);
                session.set_raining(true);
                return Ok(ReviewAction::Capture {
                    name: "601-cuts-ruts",
                    view: session.camera(),
                });
            }
            Stage::WaitForRain
                if car.vel.xz().length() < STOP_MPS
                    && session
                        .last_drainage()
                        .is_some_and(|receipt| receipt.accepted_to_date_m3 > 1.0e-7) =>
            {
                if let Some(witness) = self.wet_witness(session.trail()) {
                    self.witness = Some(witness);
                    self.enter(Stage::Depart);
                    return Ok(ReviewAction::Capture {
                        name: "rain-in-ruts",
                        view: witness.view(),
                    });
                }
            }
            Stage::Depart => {
                let witness = self.witness.ok_or("missing wet witness for departure")?;
                if witness.distance_from(car.pos) > FOCUS_HALF_M + 0.45 {
                    self.enter(Stage::ParkAway);
                    return Ok(ReviewAction::Capture {
                        name: "601-leaves-terrace",
                        view: session.camera(),
                    });
                }
            }
            Stage::ParkAway if car.vel.xz().length() < STOP_MPS => {
                let witness = self.witness.ok_or("missing wet witness before quit")?;
                let distance = witness.distance_from(car.pos);
                let sample = session.trail().sample(SUPPORT_ID, witness.xz_m);
                if distance <= FOCUS_HALF_M || sample.water_depth_m < WET_CONTACT_M {
                    return Err(format!(
                        "601 quit gate lost its wet witness: distance {distance:.3} m, water {:.6} m",
                        sample.water_depth_m
                    ));
                }
                let neptune_rain_step = serde_json::to_value(
                    session
                        .last_drainage()
                        .ok_or("missing live Neptune rain step")?,
                )
                .map_err(|error| error.to_string())?;
                write_json(
                    &self.output,
                    "expected-trail.json",
                    &session.trail().checkpoint(),
                )?;
                write_json(
                    &self.output,
                    "expected-neptune.json",
                    &session.drainage().checkpoint(),
                )?;
                fs::write(
                    self.output.join("record-wheel-telemetry.csv"),
                    &self.wheel_trace,
                )
                .map_err(|error| error.to_string())?;
                write_json(
                    &self.output,
                    "quit.json",
                    &QuitReceipt {
                        process_id: process::id(),
                        witness,
                        parked_pos_m: car.pos.to_array(),
                        parked_rotation: car.rot.to_array(),
                        distance_outside_focus_m: distance - FOCUS_HALF_M,
                        stored_cells: session.trail().cell_count(),
                        surface: sample.into(),
                        neptune_rain_step,
                        ticks: self.ticks,
                    },
                )?;
                session.set_raining(false);
                return Ok(ReviewAction::CaptureAndQuit {
                    name: "before-quit-ruts",
                    view: witness.view(),
                });
            }
            Stage::Return => {
                let moving = car.vel.xz().length_squared() >= 0.30_f32.powi(2);
                for (wheel, contact) in car.wheel_contact_telemetry().iter().enumerate() {
                    let Some(contact) = contact else { continue };
                    let sample = session
                        .trail()
                        .sample(SUPPORT_ID, contact.contact_point.xz().to_array());
                    if moving
                        && contact.load_n > 100.0
                        && sample.depth_m > 0.002
                        && sample.water_depth_m >= WET_CONTACT_M
                    {
                        self.wet_contacts += 1;
                        self.min_wet_mu =
                            self.min_wet_mu.min(car.wheels[wheel].response.mu_dyn_long);
                    }
                }
                if station >= 9.4 && self.wet_contacts >= 24 {
                    let witness = self.witness.ok_or("missing wet witness on return")?;
                    let sample = session.trail().sample(SUPPORT_ID, witness.xz_m);
                    fs::write(
                        self.output.join("return-wheel-telemetry.csv"),
                        &self.wheel_trace,
                    )
                    .map_err(|error| error.to_string())?;
                    write_json(
                        &self.output,
                        "return.json",
                        &ReturnReceipt {
                            process_id: process::id(),
                            ticks: self.ticks,
                            return_pos_m: car.pos.to_array(),
                            wet_loaded_contacts: self.wet_contacts,
                            wet_contact_min_dynamic_mu: self.min_wet_mu,
                            witness_grip_multiplier: sample
                                .grip_multiplier(TrailMaterial::Mud, 0.57),
                            witness_surface: sample.into(),
                        },
                    )?;
                    return Ok(ReviewAction::CaptureAndQuit {
                        name: "601-back-over-ruts",
                        view: session.camera(),
                    });
                }
            }
            _ => {}
        }
        Ok(ReviewAction::Continue)
    }

    fn enter(&mut self, stage: Stage) {
        eprintln!(
            "Rainline 601 review {:?} → {:?} at tick {}",
            self.stage, stage, self.ticks
        );
        self.stage = stage;
        self.stage_ticks = 0;
    }

    fn reference_witness(&self, station: f32) -> Witness {
        let p = self.route.at(station).xz();
        let forward = (self.route.at(station + 1.0).xz() - p).normalize_or(Vec2::Y);
        Witness {
            xz_m: p.to_array(),
            forward_xz: forward.to_array(),
        }
    }

    fn wet_witness(&self, trail: &ContactTrail) -> Option<Witness> {
        let reference = self.reference_witness(10.6);
        let center = Vec2::from_array(reference.xz_m);
        let (_, p) = trail
            .cells(SUPPORT_ID)
            .filter(|(p, sample)| {
                sample.water_depth_m >= WET_CONTACT_M
                    && sample.depth_m > 0.004
                    && sample.shear > 0.04
                    && Vec2::from_array(*p).distance_squared(center) < 1.85_f32.powi(2)
            })
            .map(|(p, sample)| {
                let score = sample.depth_m + 0.05 * sample.shear + 0.25 * sample.water_depth_m;
                (score, p)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        Some(Witness {
            xz_m: p,
            ..reference
        })
    }
}

impl Witness {
    fn distance_from(self, position: Vec3) -> f32 {
        (position.xz() - Vec2::from_array(self.xz_m))
            .abs()
            .max_element()
    }

    fn view(self) -> View {
        let focus = Vec2::from_array(self.xz_m);
        let along = Vec3::new(self.forward_xz[0], 0.0, self.forward_xz[1]);
        let side = along.cross(Vec3::Y);
        let origin = Vec3::new(focus.x, base_height(focus), focus.y);
        let eye = origin - along * 3.4 + side * 1.55;
        View {
            eye: eye.with_y(base_height(eye.xz()) + 1.95),
            target: origin + along * 0.9,
            fov: 44.0,
        }
    }
}

fn park(reverse: bool) -> VehicleInput {
    VehicleInput {
        throttle: if reverse { 0.18 } else { 0.06 },
        brake: if reverse { 0.0 } else { 1.0 },
        handbrake: true,
        ..Default::default()
    }
}

fn read_json<T: DeserializeOwned>(output: &Path, name: &str) -> Result<T, String> {
    let path = output.join(name);
    let bytes = fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|error| format!("{}: {error}", path.display()))
}

fn write_json(output: &Path, name: &str, value: &impl Serialize) -> Result<(), String> {
    let path = output.join(name);
    let bytes = serde_json::to_vec_pretty(value).map_err(|error| error.to_string())?;
    fs::write(&path, bytes).map_err(|error| format!("{}: {error}", path.display()))
}
