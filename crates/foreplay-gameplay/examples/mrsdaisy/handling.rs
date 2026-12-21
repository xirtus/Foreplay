use foreplay_gameplay::SIM_DT;
use foreplay_gameplay::drift::{DriftFrame, countersteer_trim};
use foreplay_gameplay::vehicle::{Vehicle, VehicleInput};

const SETTLE_TICKS: u32 = 12;
const MEASUREMENT_TICKS: u32 = 180;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum DriverProfile {
    #[default]
    Stock,
    Countersteer,
}

impl DriverProfile {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Stock => "stock",
            Self::Countersteer => "countersteer",
        }
    }

    pub(super) fn parse(name: &str) -> Option<Self> {
        match name {
            "stock" => Some(Self::Stock),
            "countersteer" => Some(Self::Countersteer),
            _ => None,
        }
    }
}

/// Profile state and the most recent handbrake release measurement.
#[derive(Default, Debug)]
pub(super) struct Recovery {
    was_braking: bool,
    settled_ticks: u32,
    entry_sign: f32,
    pub(super) release_tick: Option<u32>,
    pub(super) settle_s: Option<f32>,
    pub(super) peak_yaw_rad_s: f32,
    pub(super) opposite_angle_rad: f32,
    pub(super) peak_trim: f32,
}

impl Recovery {
    pub(super) fn input(
        &mut self,
        profile: DriverProfile,
        requested: VehicleInput,
        tick: u32,
        car: &Vehicle,
        angle: f32,
    ) -> VehicleInput {
        if self.was_braking && !requested.handbrake {
            *self = Self {
                release_tick: Some(tick),
                entry_sign: angle.signum(),
                ..Self::default()
            };
        }
        self.was_braking = requested.handbrake;
        let Some(elapsed) = self.release_tick.map(|release| tick - release) else {
            return requested;
        };
        let supported = car.wheel_contact_telemetry().iter().flatten().count() >= 3;
        if profile == DriverProfile::Stock
            || requested.handbrake
            || requested.steer.abs() >= 0.9
            || !supported
        {
            return requested;
        }

        let trim = countersteer_trim(angle, car.ang.y, car.vel.with_y(0.0).length(), elapsed);
        let steer = (requested.steer + trim).clamp(-1.0, 1.0);
        self.peak_trim = self.peak_trim.max((steer - requested.steer).abs());
        VehicleInput { steer, ..requested }
    }

    pub(super) fn observe(&mut self, tick: u32, car: &Vehicle, frame: &DriftFrame, grounded: u8) {
        let Some(release) = self.release_tick else {
            return;
        };
        let elapsed = tick - release;
        if self.was_braking || elapsed >= MEASUREMENT_TICKS {
            return;
        }
        self.peak_yaw_rad_s = self.peak_yaw_rad_s.max(car.ang.y.abs());
        self.opposite_angle_rad = self
            .opposite_angle_rad
            .max(-self.entry_sign * frame.angle_rad);
        if self.settle_s.is_none() {
            let settled = grounded >= 3
                && frame.speed_mps >= 3.0
                && frame.angle_rad.abs() <= 7.0_f32.to_radians()
                && car.ang.y.abs() <= 0.35;
            self.settled_ticks = if settled { self.settled_ticks + 1 } else { 0 };
            if self.settled_ticks == SETTLE_TICKS {
                self.settle_s = Some((elapsed + 1) as f32 * SIM_DT);
            }
        }
    }
}
