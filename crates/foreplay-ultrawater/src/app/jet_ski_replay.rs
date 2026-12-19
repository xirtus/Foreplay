//! Fixed-step manual jet-ski input and water-contact telemetry.

use crate::app::frame::Frame;
use crate::scene::navigation::NavKey;
use serde::Serialize;

const STEP: f64 = 1.0 / 60.0;
const ACCELERATE: u32 = 24;
const TURN_LEFT: u32 = 50;
const TURN_RIGHT: u32 = 85;

/// Positive simulation steps needed to exercise both turns at 60 Hz.
pub const MIN_JET_SKI_REPLAY_STEPS: u32 = 120;

/// Observations from the regular navigation, hull water queries and wake.
#[derive(Debug, Serialize)]
pub struct JetSkiReplayStats {
    pub steps: u32,
    pub start_position_m: [f64; 3],
    pub end_position_m: [f64; 3],
    pub distance_m: f64,
    pub peak_speed_mps: f64,
    pub minimum_throttle: f64,
    pub final_throttle: f64,
    pub left_turn_rad: f64,
    pub right_turn_rad: f64,
    pub min_water_contact: f64,
    pub max_water_contact: f64,
    pub wake_steps: u32,
    pub spray_steps: u32,
    pub wet_wake_steps: u32,
    pub hull_water_samples: u32,
    pub hull_water_range_m: f64,
    pub max_chase_target_offset_m: f64,
}

/// A scripted S, W, W+A, W+D, W sequence through the player's input path.
/// Select a ride view first. Call the step methods around rendered 1/60 s
/// steps, leaving the zero-time boot frame outside the replay. Wait for GPU
/// completion between frames when comparing captures across render backends.
pub struct JetSkiReplay {
    stats: JetSkiReplayStats,
    previous_yaw: f64,
    last_query_time: Option<f64>,
    hull_water_extrema: Option<[f64; 2]>,
}

impl JetSkiReplay {
    pub fn begin(frame: &Frame) -> Result<Self, String> {
        let (pilot, body) = frame
            .pilot_body()
            .ok_or("select a jet-ski view for the replay")?;
        if !frame.riding() || pilot.manual || frame.elapsed != 0.0 {
            return Err("the jet-ski replay needs a freshly selected chase camera".into());
        }
        Ok(Self {
            stats: JetSkiReplayStats {
                steps: 0,
                start_position_m: body.pos,
                end_position_m: body.pos,
                distance_m: 0.0,
                peak_speed_mps: 0.0,
                minimum_throttle: pilot.throttle,
                final_throttle: pilot.throttle,
                left_turn_rad: 0.0,
                right_turn_rad: 0.0,
                min_water_contact: 1.0,
                max_water_contact: 0.0,
                wake_steps: 0,
                spray_steps: 0,
                wet_wake_steps: 0,
                hull_water_samples: 0,
                hull_water_range_m: 0.0,
                max_chase_target_offset_m: 0.0,
            },
            previous_yaw: pilot.yaw,
            last_query_time: None,
            hull_water_extrema: None,
        })
    }

    pub fn before_step(&mut self, frame: &mut Frame) {
        match self.stats.steps {
            0 => frame.key_down(NavKey::S, false),
            ACCELERATE => {
                frame.key_up(NavKey::S, false);
                frame.key_down(NavKey::W, false);
            }
            TURN_LEFT => frame.key_down(NavKey::A, false),
            TURN_RIGHT => {
                frame.key_up(NavKey::A, false);
                frame.key_down(NavKey::D, false);
            }
            MIN_JET_SKI_REPLAY_STEPS => frame.key_up(NavKey::D, false),
            _ => {}
        }
    }

    pub fn after_step(&mut self, frame: &Frame) -> Result<(), String> {
        let (pilot, body) = frame.pilot_body().ok_or("jet-ski replay lost the pilot")?;
        let stats = &mut self.stats;
        let expected_time = f64::from(stats.steps + 1) * STEP;
        if !frame.riding() || !pilot.manual || (frame.elapsed - expected_time).abs() > 1e-8 {
            return Err("jet-ski replay lost chase control or its 60 Hz step".into());
        }
        if !body
            .pos
            .iter()
            .chain(&frame.pose.target)
            .copied()
            .chain([pilot.yaw, pilot.speed, pilot.throttle, pilot.contact])
            .all(f64::is_finite)
        {
            return Err("jet-ski replay produced non-finite motion or contact".into());
        }

        let yaw_change = pilot.yaw - self.previous_yaw;
        match stats.steps {
            TURN_LEFT..TURN_RIGHT => stats.left_turn_rad += yaw_change,
            TURN_RIGHT..MIN_JET_SKI_REPLAY_STEPS => stats.right_turn_rad -= yaw_change,
            _ => {}
        }
        self.previous_yaw = pilot.yaw;
        stats.distance_m += distance_xz(body.pos, stats.end_position_m);
        stats.end_position_m = body.pos;
        stats.peak_speed_mps = stats.peak_speed_mps.max(pilot.speed);
        stats.minimum_throttle = stats.minimum_throttle.min(pilot.throttle);
        stats.final_throttle = pilot.throttle;
        stats.min_water_contact = stats.min_water_contact.min(pilot.contact);
        stats.max_water_contact = stats.max_water_contact.max(pilot.contact);
        stats.wake_steps += u32::from(frame.wake.active);
        stats.spray_steps += u32::from(frame.wake.spraying);
        stats.wet_wake_steps += u32::from(frame.wake.active && pilot.contact >= 0.5);
        stats.max_chase_target_offset_m = stats
            .max_chase_target_offset_m
            .max(distance_xz(body.pos, frame.pose.target));

        if let Some(time) = frame.floaters.last_result_time
            && self.last_query_time != Some(time)
            && body.last_disp.iter().all(|value| value.is_finite())
        {
            self.last_query_time = Some(time);
            let height = body
                .water
                .chunks_exact(4)
                .map(|probe| f64::from(probe[0]))
                .sum::<f64>()
                / body.world.len() as f64;
            let [low, high] = self.hull_water_extrema.get_or_insert([height; 2]);
            *low = low.min(height);
            *high = high.max(height);
            stats.hull_water_samples += 1;
            stats.hull_water_range_m = *high - *low;
        }
        stats.steps += 1;
        Ok(())
    }

    /// Release input and validate the replay's motion, chase camera, and wet wake.
    pub fn finish(self, frame: &mut Frame) -> Result<JetSkiReplayStats, String> {
        frame.reset_navigation();
        let stats = self.stats;
        if stats.steps < MIN_JET_SKI_REPLAY_STEPS {
            return Err(format!(
                "jet-ski replay needs at least {MIN_JET_SKI_REPLAY_STEPS} positive steps"
            ));
        }
        if stats.distance_m < 8.0
            || stats.peak_speed_mps < 5.0
            || stats.minimum_throttle > 0.8
            || stats.final_throttle < 0.95
            || stats.left_turn_rad < 0.1
            || stats.right_turn_rad < 0.1
            || stats.wet_wake_steps < 20
            || stats.spray_steps == 0
            || stats.hull_water_samples < 15
            || stats.hull_water_range_m < 0.05
            || stats.max_chase_target_offset_m > 4.0
        {
            return Err(format!(
                "jet-ski replay missed its control or water-contact gate: {stats:?}"
            ));
        }
        Ok(stats)
    }
}

fn distance_xz(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] - b[0]).hypot(a[2] - b[2])
}
