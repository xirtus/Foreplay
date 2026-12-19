//! Port of the input logic of `src/scene/navigation.js` (Ultra Water, MIT,
//! (c) 2026 Humpalumps): WASD and a touch stick either steer the jet ski
//! (when the camera follows it) or move the free camera horizontally, with an
//! exponential velocity response integrated analytically. The DOM (stick
//! element, pointer capture, listeners) is not ported: the host forwards key /
//! stick / blur events to [`Navigation`].
//!
//! `getPilot()` upstream is `tracking ? pilot : null`; every call here takes the
//! pilot (if any) and `tracking`, so a pilot that stops being followed is
//! released (its keys cleared) exactly as upstream.

// Faithful translation of the JS (constants, loops and NaN-sensitive comparisons).
#![allow(clippy::collapsible_if, clippy::neg_cmp_op_on_partial_ord)]
use crate::scene::routes::{JetPilot, OrbitControls, PilotKey};
use crate::scene::js_math::{self, hypot2};

/// A navigation key (`KeyW`, `KeyA`, `KeyS`, `KeyD`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavKey {
    W,
    A,
    S,
    D,
}

impl NavKey {
    fn bit(self) -> u8 {
        match self {
            Self::W => 1,
            Self::A => 2,
            Self::S => 4,
            Self::D => 8,
        }
    }
}

/// Callbacks upstream (`freeCamera()`, `stopTour()`), returned as events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavEvent {
    /// `freeCamera()`: the player took the camera (stop tracking / touring).
    FreeCamera,
    /// `stopTour()`: manual steering engaged; recompute track bounds.
    StopTour,
}

/// The pilot the input may drive: `getPilot()` = `tracking ? pilot : null`.
pub struct PilotSlot<'a> {
    pub pilot: Option<&'a mut JetPilot>,
    pub tracking: bool,
}

/// `mountNavigation(...)` state.
#[derive(Clone, Debug, Default)]
pub struct Navigation {
    keys: u8,
    pub stick_x: f64,
    pub stick_y: f64,
    pub right: f64,
    pub forward: f64,
    pub boost: bool,
    pub vx: f64,
    pub vz: f64,
    /// Whether a pilot is being driven (upstream `driver`).
    driver: bool,
}

/// `makeStick` `sample(e)`: pointer offset from the pad centre to a stick
/// vector, with a 14% dead zone, saturating at `radius` (31% of the pad width).
/// Screen y points down; the result's y is forward.
pub fn stick_vector(dx: f64, dy: f64, radius: f64) -> (f64, f64) {
    let distance = hypot2(dx, dy);
    let strength = 0f64.max(1f64.min(distance / radius) - 0.14) / 0.86;
    let gain = if distance != 0.0 { strength / distance } else { 0.0 };
    (dx * gain, -dy * gain)
}

impl Navigation {
    pub fn new() -> Self {
        Self::default()
    }

    fn has(&self, k: NavKey) -> bool {
        self.keys & k.bit() != 0
    }

    /// `releaseDriver()`.
    fn release_driver(&mut self, slot: &mut PilotSlot<'_>) {
        if !self.driver {
            return;
        }
        if let Some(p) = slot.pilot.as_deref_mut() {
            p.keys = 0;
        }
        self.driver = false;
    }

    /// `input()`: map keys + stick onto the pilot's buttons, or free the camera.
    pub fn input(&mut self, slot: &mut PilotSlot<'_>, events: &mut Vec<NavEvent>) {
        let b = |v: bool| if v { 1.0 } else { 0.0 };
        let x = b(self.has(NavKey::D)) - b(self.has(NavKey::A)) + self.stick_x;
        let y = b(self.has(NavKey::W)) - b(self.has(NavKey::S)) + self.stick_y;
        let length = 1f64.max(hypot2(x, y));
        self.right = x / length;
        self.forward = y / length;
        let wants = (self.right != 0.0 || self.forward != 0.0) && slot.tracking && slot.pilot.is_some();
        if self.driver && !wants {
            self.release_driver(slot);
        }
        if wants {
            let start = !self.driver;
            self.driver = true;
            let pilot = slot.pilot.as_deref_mut().expect("pilot");
            let threshold = 0.35 * self.right.abs().max(self.forward.abs());
            pilot.steer(PilotKey::W, self.forward > threshold);
            pilot.steer(PilotKey::S, self.forward < -threshold);
            pilot.steer(PilotKey::A, self.right < -threshold);
            pilot.steer(PilotKey::D, self.right > threshold);
            if start {
                events.push(NavEvent::StopTour);
            }
        } else if self.right != 0.0 || self.forward != 0.0 {
            events.push(NavEvent::FreeCamera);
        }
    }

    /// `keydown` listener (call only for unmodified, non-repeat presses outside
    /// text fields; `disabled` is the host's benchmark / capture state).
    pub fn key_down(&mut self, key: Option<NavKey>, shift: bool, disabled: bool, slot: &mut PilotSlot<'_>, events: &mut Vec<NavEvent>) {
        if disabled {
            return;
        }
        self.boost = shift;
        let Some(key) = key else { return };
        self.keys |= key.bit();
        self.input(slot, events);
    }

    /// `keyup` listener.
    pub fn key_up(&mut self, key: Option<NavKey>, shift: bool, slot: &mut PilotSlot<'_>, events: &mut Vec<NavEvent>) {
        self.boost = shift;
        if let Some(key) = key {
            if self.keys & key.bit() != 0 {
                self.keys &= !key.bit();
                self.input(slot, events);
            }
        }
    }

    /// The stick's `move(x, y)` callback (see [`stick_vector`]).
    pub fn stick(&mut self, x: f64, y: f64, slot: &mut PilotSlot<'_>, events: &mut Vec<NavEvent>) {
        self.stick_x = x;
        self.stick_y = y;
        self.input(slot, events);
    }

    /// `reset()` (blur, visibility change, focus into a text field, resize with a stick).
    pub fn reset(&mut self, slot: &mut PilotSlot<'_>) {
        self.keys = 0;
        self.release_driver(slot);
        self.right = 0.0;
        self.forward = 0.0;
        self.stick_x = 0.0;
        self.stick_y = 0.0;
        self.vx = 0.0;
        self.vz = 0.0;
        self.boost = false;
    }

    /// `step(dt)`: free-camera travel at 3.6..75 m/s by height (x3 with Shift),
    /// moving both ends of the orbit target.
    pub fn step(&mut self, dt: f64, controls: &mut OrbitControls, disabled: bool, slot: &mut PilotSlot<'_>, events: &mut Vec<NavEvent>) {
        if !(self.right != 0.0 || self.forward != 0.0 || self.vx != 0.0 || self.vz != 0.0) {
            return;
        }
        if disabled {
            return self.reset(slot);
        }
        if self.driver {
            if slot.tracking && slot.pilot.is_some() {
                return;
            }
            self.input(slot, events);
            if self.driver {
                return;
            }
        }
        if !(dt > 0.0) {
            return;
        }
        let height = controls.target[1] + js_math::sin(controls.pitch) * controls.distance;
        let speed = 75f64.min(3.6f64.max(height * 0.25)) * if self.boost { 3.0 } else { 1.0 };
        let (sin, cos) = (js_math::sin(controls.yaw), js_math::cos(controls.yaw));
        let x = speed * (self.right * cos - self.forward * sin);
        let z = speed * (-self.forward * cos - self.right * sin);
        let snap = controls.reduced_motion;
        let response = 18.0;
        let mix = if snap { 1.0 } else { -libm::expm1(-response * dt) };
        let lag = if snap { 0.0 } else { mix / response };
        let dx = x * dt + (self.vx - x) * lag;
        let dz = z * dt + (self.vz - z) * lag;
        self.vx += (x - self.vx) * mix;
        self.vz += (z - self.vz) * mix;
        if self.right == 0.0 && self.forward == 0.0 && self.vx.abs() + self.vz.abs() < 0.00001 {
            self.vx = 0.0;
            self.vz = 0.0;
        }
        controls.target[0] += dx;
        controls.target[2] += dz;
        controls.desired_target[0] += dx;
        controls.desired_target[2] += dz;
    }
}
