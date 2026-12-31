// SPDX-License-Identifier: MPL-2.0
//! Drive the real Rainline walker through the three soft-ground surfaces.

use crate::rainline::{
    View,
    contact_trail::drive::DriveSession,
    foot_surface::{self, FootZone},
    walk::{WalkEvents, WalkInput},
};
use bevy_math::{Vec2, Vec3, Vec3Swizzles};
use foreplay_terrain::contact_trail::{
    ContactTrail, ContactTrailCheckpoint, TrailMaterial, window::TrailWindow,
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::{BTreeMap, VecDeque},
    fs,
    path::{Path, PathBuf},
    process,
};

const WALK_END_M: f32 = 2.85;
const SLIDE_START_M: f32 = 4.1;
const OUTSIDE_M: f32 = 8.5;
const WINDOW_SIDE_M: f32 = 3.2;

pub(crate) enum ReviewAction {
    Continue,
    Capture { name: &'static str, view: View },
    Quit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Approach,
    Walk,
    Accelerate,
    Slide,
    Leave,
    Weather,
    Done,
}

#[derive(Clone, Copy)]
struct Pass {
    zone: &'static FootZone,
    direction: Vec2,
    start: Vec2,
}

impl Pass {
    fn progress(self, position: Vec2) -> f32 {
        (position - self.start).dot(self.direction)
    }

    fn point(self, distance: f32) -> Vec2 {
        self.start + self.direction * distance
    }

    fn steer(self, position: Vec2, distance: f32) -> Vec2 {
        (self.point(self.progress(position) + distance) - position).normalize_or(self.direction)
    }

    fn frame(self) -> View {
        let focus = self.point(3.4);
        let target = Vec3::new(focus.x, self.zone.height(focus), focus.y);
        let along = Vec3::new(self.direction.x, 0.0, self.direction.y);
        View {
            eye: target - along * 4.5 + along.cross(Vec3::Y) * 1.3 + Vec3::Y * 2.6,
            target: target + along * 0.45,
            fov: 53.0,
        }
    }

    fn sole_frame(self, center: Vec2) -> View {
        let target = Vec3::new(center.x, self.zone.height(center), center.y);
        let along = Vec3::new(self.direction.x, 0.0, self.direction.y);
        View {
            eye: target - along * 0.28 + along.cross(Vec3::Y) * 0.20 + Vec3::Y * 0.94,
            target: target + along * 0.025,
            fov: 32.0,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SurfaceEvidence {
    footfalls: usize,
    slide_stamps: usize,
    slide_moving_distance_m: f32,
    print_at_m: [f32; 2],
    print_depth_m: f32,
    rim_height_m: f32,
    slide_at_m: [f32; 2],
    slide_depth_m: f32,
    tread_relief_m: f32,
    print_water_depth_m: f32,
    storage_m3: f64,
}

#[derive(Serialize, Deserialize)]
struct QuitEvidence {
    process_id: u32,
    ticks: u32,
    parked_eye_m: [f32; 3],
    materials: BTreeMap<String, SurfaceEvidence>,
    neptune_accepted_m3: f64,
    neptune_supplied_m3: f64,
    weather_step: serde_json::Value,
}

#[derive(Serialize)]
struct ResumeEvidence {
    process_id: u32,
    prior_process_id: u32,
    saved_player_position_error_m: f32,
    restored_foot_cells: usize,
    matching_projection_texels: BTreeMap<String, usize>,
}

pub(crate) struct Review {
    output: PathBuf,
    passes: [Pass; 3],
    pass_index: usize,
    stage: Stage,
    ticks: u32,
    stage_ticks: u32,
    evidence: [SurfaceEvidence; 3],
    quit: Option<QuitEvidence>,
    queue: VecDeque<ReviewAction>,
    painted_boots: Vec<Vec2>,
    slide_began: bool,
    last_slide_point: Option<Vec2>,
    neptune_supplied_m3: f64,
}

impl Review {
    pub(crate) fn new(phase: &str, output: &Path) -> Result<Self, String> {
        fs::create_dir_all(output).map_err(|error| error.to_string())?;
        let zones = foot_surface::zones()?;
        let passes = std::array::from_fn(|index| {
            let zone = &zones[index];
            let reverse = index == 1;
            Pass {
                zone,
                direction: if reverse { -zone.forward } else { zone.forward },
                start: zone.point(if reverse { zone.length_m - 0.20 } else { 0.20 }, 0.0),
            }
        });
        let quit = match phase {
            "record" => None,
            "reload" => Some(read_json(output, "foot-quit.json")?),
            _ => return Err("foot play review expects phase record or reload".into()),
        };
        Ok(Self {
            output: output.to_owned(),
            passes,
            pass_index: 0,
            stage: Stage::Approach,
            stage_ticks: 0,
            ticks: 0,
            evidence: Default::default(),
            quit,
            queue: VecDeque::new(),
            painted_boots: Vec::new(),
            slide_began: false,
            last_slide_point: None,
            neptune_supplied_m3: 0.0,
        })
    }

    pub(crate) fn initial_eye(&self) -> Option<Vec3> {
        let pass = self.passes[0];
        let p = pass.start;
        self.quit
            .is_none()
            .then(|| Vec3::new(p.x, pass.zone.height(p) + 1.68, p.y))
    }

    pub(crate) fn output(&self) -> &Path {
        &self.output
    }

    pub(crate) fn queued_action(&mut self) -> Option<ReviewAction> {
        self.queue.pop_front()
    }

    pub(crate) fn on_resume(
        &mut self,
        eye: Vec3,
        session: &DriveSession,
    ) -> Result<Option<ReviewAction>, String> {
        let Some(quit) = &self.quit else {
            if session.foot_trail().cell_count() != 0 || session.occupied() {
                return Err("foot record requires an empty on-foot player slot".into());
            }
            return Ok(None);
        };
        let expected: ContactTrailCheckpoint = read_json(&self.output, "expected-foot-trail.json")?;
        let neptune = read_json(&self.output, "expected-foot-neptune.json")?;
        if session.occupied()
            || quit.process_id == process::id()
            || session.foot_trail().checkpoint() != expected
            || session.drainage().checkpoint() != neptune
        {
            return Err("reopened Rainline player did not restore the exact on-foot terrain and Neptune state".into());
        }
        let position_error = eye.distance(Vec3::from_array(quit.parked_eye_m));
        if !position_error.is_finite() || position_error > 0.002 {
            return Err(format!(
                "on-foot resume position differs by {position_error:.5} m"
            ));
        }
        let before = ContactTrail::restore(expected).map_err(|error| error.to_string())?;
        let mut matching = BTreeMap::new();
        for pass in self.passes {
            let material = slug(pass.zone.material);
            let center = quit
                .materials
                .get(material)
                .ok_or("missing saved footprint witness")?
                .print_at_m;
            let mut a = TrailWindow::new(&before, pass.zone.support_id, WINDOW_SIDE_M, 256)?;
            let mut b = TrailWindow::new(
                session.foot_trail(),
                pass.zone.support_id,
                WINDOW_SIDE_M,
                256,
            )?;
            a.recenter(center)?;
            b.recenter(eye.xz().to_array())?;
            b.recenter(center)?;
            if a.pixels() != b.pixels() {
                return Err(format!("{material} tread projection differs after restore"));
            }
            matching.insert(material.to_string(), b.pixels().len());
        }
        write_json(
            &self.output,
            "foot-resume.json",
            &ResumeEvidence {
                process_id: process::id(),
                prior_process_id: quit.process_id,
                saved_player_position_error_m: position_error,
                restored_foot_cells: session.foot_trail().cell_count(),
                matching_projection_texels: matching,
            },
        )?;
        self.queue_material_frames(true);
        self.enter(Stage::Done);
        Ok(self.queued_action())
    }

    pub(crate) fn input(&mut self, eye: Vec3, _session: &DriveSession) -> WalkInput {
        let pass = self.passes[self.pass_index];
        let p = eye.xz();
        let (direction, sprint, slide) = match self.stage {
            Stage::Approach => ((pass.start - p).normalize_or_zero(), false, false),
            Stage::Walk => (pass.steer(p, 0.9), false, false),
            Stage::Accelerate => (pass.steer(p, 1.1), true, false),
            Stage::Slide => (pass.steer(p, 1.1), !self.slide_began, !self.slide_began),
            Stage::Leave => ((self.leave_target() - p).normalize_or_zero(), false, false),
            Stage::Weather | Stage::Done => (Vec2::ZERO, false, false),
        };
        WalkInput {
            direction,
            sprint,
            slide,
        }
    }

    pub(crate) fn after_tick(
        &mut self,
        eye: Vec3,
        session: &mut DriveSession,
        events: WalkEvents,
    ) -> Result<ReviewAction, String> {
        self.ticks += 1;
        self.stage_ticks += 1;
        if session.weather_tick() == 0
            && let Some(receipt) = session.last_drainage()
        {
            self.neptune_supplied_m3 += receipt
                .foot_surfaces
                .iter()
                .map(|surface| surface.from_neptune_m3)
                .sum::<f64>();
        }
        let pass = self.passes[self.pass_index];
        let position = eye.xz();
        if self.stage_ticks > 2_400 || !eye.is_finite() {
            return Err(format!(
                "{} {:?} stopped making progress at tick {}, eye {:?}, speed {:.2}, active slide {}, recorded steps {}, slide stamps {}",
                slug(pass.zone.material),
                self.stage,
                self.ticks,
                eye,
                events.speed_mps,
                events.sliding,
                self.evidence[self.pass_index].footfalls,
                self.evidence[self.pass_index].slide_stamps,
            ));
        }
        match self.stage {
            Stage::Approach if position.distance(pass.start) < 0.22 => {
                self.painted_boots.clear();
                self.enter(Stage::Walk);
            }
            Stage::Walk => {
                let evidence = &mut self.evidence[self.pass_index];
                if let Some(point) = events.step_at.filter(|point| pass.zone.owns(*point)) {
                    evidence.footfalls += usize::from(events.steps);
                    self.painted_boots.push(point);
                }
                if pass.progress(position) >= WALK_END_M && evidence.footfalls >= 4 {
                    // Capture the mature print on the open middle of the lane.
                    // The first boot plant can still be in the rough approach.
                    let open_middle = pass.point(2.25);
                    let center = self
                        .painted_boots
                        .iter()
                        .copied()
                        .min_by(|a, b| {
                            a.distance_squared(open_middle)
                                .total_cmp(&b.distance_squared(open_middle))
                        })
                        .ok_or("walking reached the tread camera without a planted boot")?;
                    measure_print(evidence, pass, session.foot_trail(), center);
                    if evidence.print_depth_m <= 0.001 || evidence.rim_height_m <= 0.0005 {
                        return Err(format!(
                            "{} has no visible raised boot relief",
                            slug(pass.zone.material)
                        ));
                    }
                    self.enter(Stage::Accelerate);
                    return Ok(ReviewAction::Capture {
                        name: frame_name(pass.zone.material, "tread"),
                        view: pass.sole_frame(center),
                    });
                }
            }
            Stage::Accelerate if pass.progress(position) >= SLIDE_START_M => {
                self.slide_began = false;
                self.last_slide_point = None;
                self.enter(Stage::Slide);
            }
            Stage::Slide => {
                if events.sliding {
                    self.slide_began = true;
                }
                if let Some(point) = events.slide_at.filter(|point| pass.zone.owns(*point)) {
                    let evidence = &mut self.evidence[self.pass_index];
                    evidence.slide_stamps += usize::from(events.slide_stamps);
                    let sample = session
                        .foot_trail()
                        .sample(pass.zone.support_id, point.to_array());
                    if sample.depth_m > evidence.slide_depth_m {
                        evidence.slide_depth_m = sample.depth_m;
                        evidence.slide_at_m = point.to_array();
                    }
                    if let Some(prior) = self.last_slide_point {
                        evidence.slide_moving_distance_m += point.distance(prior);
                    }
                    self.last_slide_point = Some(point);
                }
                if self.slide_began && !events.sliding {
                    let evidence = &self.evidence[self.pass_index];
                    if evidence.slide_stamps < 2 || evidence.slide_moving_distance_m < 0.25 {
                        return Err(format!(
                            "{} slide left its supported lane early",
                            slug(pass.zone.material)
                        ));
                    }
                    if self.pass_index + 1 < self.passes.len() {
                        self.pass_index += 1;
                        self.enter(Stage::Approach);
                    } else {
                        session.set_raining(true);
                        self.enter(Stage::Leave);
                    }
                }
            }
            Stage::Leave if position.distance(self.leave_target()) < 0.30 => {
                self.enter(Stage::Weather)
            }
            Stage::Weather
                if self.stage_ticks >= 120
                    && events.speed_mps < 0.10
                    && self.neptune_supplied_m3 > 1e-7 =>
            {
                if let Some(rain) = session
                    .last_drainage()
                    .filter(|rain| rain.accepted_to_date_m3 > 1e-7)
                {
                    let accepted = rain.accepted_to_date_m3;
                    let weather = serde_json::to_value(rain).map_err(|error| error.to_string())?;
                    self.record_quit(eye, session, accepted, weather)?;
                    self.queue_material_frames(false);
                    self.enter(Stage::Done);
                    return Ok(self.queued_action().unwrap_or(ReviewAction::Quit));
                }
            }
            _ => {}
        }
        Ok(ReviewAction::Continue)
    }

    fn leave_target(&self) -> Vec2 {
        let pass = self.passes[self.passes.len() - 1];
        pass.point(pass.zone.length_m + OUTSIDE_M)
    }

    fn enter(&mut self, stage: Stage) {
        eprintln!(
            "Rainline foot review {} {:?} → {:?} at tick {}",
            slug(self.passes[self.pass_index].zone.material),
            self.stage,
            stage,
            self.ticks
        );
        self.stage = stage;
        self.stage_ticks = 0;
    }

    fn queue_material_frames(&mut self, reload: bool) {
        let moment = if reload {
            "after-reload"
        } else {
            "before-quit"
        };
        self.queue
            .extend(self.passes.map(|pass| ReviewAction::Capture {
                name: frame_name(pass.zone.material, moment),
                view: pass.frame(),
            }));
        self.queue.push_back(ReviewAction::Quit);
    }

    fn record_quit(
        &mut self,
        eye: Vec3,
        session: &mut DriveSession,
        accepted: f64,
        weather: serde_json::Value,
    ) -> Result<(), String> {
        let trail = session.foot_trail();
        let cell_area = f64::from(trail.config().cell_size_m).powi(2);
        let materials = self
            .passes
            .iter()
            .zip(&mut self.evidence)
            .map(|(pass, evidence)| {
                evidence.print_water_depth_m = trail
                    .sample(pass.zone.support_id, evidence.print_at_m)
                    .water_depth_m;
                evidence.storage_m3 = trail
                    .cells(pass.zone.support_id)
                    .map(|(_, cell)| f64::from(cell.water_depth_m) * cell_area)
                    .sum();
                (slug(pass.zone.material).to_string(), evidence.clone())
            })
            .collect();
        write_json(
            &self.output,
            "expected-foot-trail.json",
            &trail.checkpoint(),
        )?;
        write_json(
            &self.output,
            "expected-foot-neptune.json",
            &session.drainage().checkpoint(),
        )?;
        write_json(
            &self.output,
            "foot-quit.json",
            &QuitEvidence {
                process_id: process::id(),
                ticks: self.ticks,
                parked_eye_m: eye.to_array(),
                materials,
                neptune_accepted_m3: accepted,
                neptune_supplied_m3: self.neptune_supplied_m3,
                weather_step: weather,
            },
        )?;
        session.set_raining(false);
        Ok(())
    }
}

fn measure_print(evidence: &mut SurfaceEvidence, pass: Pass, trail: &ContactTrail, center: Vec2) {
    evidence.print_at_m = center.to_array();
    let area = trail
        .cells(pass.zone.support_id)
        .filter(|(p, _)| Vec2::from_array(*p).distance_squared(center) < 0.23_f32.powi(2));
    for (_, sample) in area {
        evidence.print_depth_m = evidence.print_depth_m.max(sample.depth_m);
        evidence.rim_height_m = evidence.rim_height_m.max(sample.rim_m);
    }
    let [a, b, c, d] = foot_surface::tread_probes(center, pass.direction)
        .map(|p| trail.sample(pass.zone.support_id, p.to_array()).depth_m);
    evidence.tread_relief_m = 0.5 * (a - 2.0 * b + c).abs().max((b - 2.0 * c + d).abs());
}

fn slug(material: TrailMaterial) -> &'static str {
    match material {
        TrailMaterial::Snow => "snow",
        TrailMaterial::Sand => "sand",
        TrailMaterial::Mud => "mud",
    }
}

fn frame_name(material: TrailMaterial, moment: &str) -> &'static str {
    match (material, moment) {
        (TrailMaterial::Snow, "tread") => "snow-tread",
        (TrailMaterial::Sand, "tread") => "sand-tread",
        (TrailMaterial::Mud, "tread") => "mud-tread",
        (TrailMaterial::Snow, "before-quit") => "snow-before-quit",
        (TrailMaterial::Sand, "before-quit") => "sand-before-quit",
        (TrailMaterial::Mud, "before-quit") => "mud-before-quit",
        (TrailMaterial::Snow, _) => "snow-after-reload",
        (TrailMaterial::Sand, _) => "sand-after-reload",
        (TrailMaterial::Mud, _) => "mud-after-reload",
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
