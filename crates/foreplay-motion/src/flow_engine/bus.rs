// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Unified per-actor control, style, prosody, probe, and event bus for Instinct FLOW.

use crate::control::Wish;
use crate::feeling::Feels;
use crate::speech::Phone;
use bevy_math::Vec3;

/// Continuous 12D style & affective conditioning vector (driven by Eris or gameplay).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StyleVector {
    pub fatigue: f32,         // 0..1
    pub fear: f32,            // 0..1
    pub confidence: f32,      // 0..1
    pub anger: f32,           // 0..1
    pub sadness: f32,         // 0..1
    pub joy: f32,             // 0..1
    pub injured_left: f32,    // 0..1
    pub injured_right: f32,   // 0..1
    pub age: f32,             // 0 (youth) .. 1 (elder)
    pub heaviness: f32,       // 0 (light) .. 1 (heavy/burdened)
    pub superhero_power: f32, // 0 (mortal) .. 1 (apex cinematic)
    pub martial_tension: f32, // 0 (relaxed) .. 1 (coiled combat)
}

impl StyleVector {
    pub const DIM: usize = 12;

    #[inline]
    #[must_use]
    pub fn as_array(&self) -> [f32; Self::DIM] {
        [
            self.fatigue,
            self.fear,
            self.confidence,
            self.anger,
            self.sadness,
            self.joy,
            self.injured_left,
            self.injured_right,
            self.age,
            self.heaviness,
            self.superhero_power,
            self.martial_tension,
        ]
    }

    #[inline]
    #[must_use]
    pub fn from_array(a: [f32; Self::DIM]) -> Self {
        Self {
            fatigue: a[0].clamp(0.0, 1.0),
            fear: a[1].clamp(0.0, 1.0),
            confidence: a[2].clamp(0.0, 1.0),
            anger: a[3].clamp(0.0, 1.0),
            sadness: a[4].clamp(0.0, 1.0),
            joy: a[5].clamp(0.0, 1.0),
            injured_left: a[6].clamp(0.0, 1.0),
            injured_right: a[7].clamp(0.0, 1.0),
            age: a[8].clamp(0.0, 1.0),
            heaviness: a[9].clamp(0.0, 1.0),
            superhero_power: a[10].clamp(0.0, 1.0),
            martial_tension: a[11].clamp(0.0, 1.0),
        }
    }

    /// Bridge directly from `feeling::Feels` (`[happy, sad, angry, afraid, ...]`).
    #[inline]
    #[must_use]
    pub fn from_feels(f: &Feels) -> Self {
        Self {
            joy: f[0].clamp(0.0, 1.0),
            sadness: f[1].clamp(0.0, 1.0),
            anger: f[2].clamp(0.0, 1.0),
            fear: f[3].clamp(0.0, 1.0),
            ..Self::default()
        }
    }

    #[inline]
    #[must_use]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let a = self.as_array();
        let b = other.as_array();
        let k = t.clamp(0.0, 1.0);
        let mut out = [0.0; Self::DIM];
        for i in 0..Self::DIM {
            out[i] = a[i] + (b[i] - a[i]) * k;
        }
        Self::from_array(out)
    }
}

/// Real-time speech prosody packet feeding co-speech gestures and face micro-life.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProsodyFrame {
    pub speaking: bool,
    pub phone: Phone,
    pub rms_energy: f32,     // 0..1 normalized loudness
    pub pitch_norm: f32,     // -1..1 relative to speaker baseline
    pub pitch_slope: f32,    // rising (+), falling (-)
    pub syllable_onset: f32, // 0..1 transient pulse
    pub emphasis: f32,       // 0..1 accented beat
    pub pause_sec: f32,      // time since last voiced syllable
}

impl Default for ProsodyFrame {
    fn default() -> Self {
        Self {
            speaking: false,
            phone: Phone::Rest,
            rms_energy: 0.0,
            pitch_norm: 0.0,
            pitch_slope: 0.0,
            syllable_onset: 0.0,
            emphasis: 0.0,
            pause_sec: 1.0,
        }
    }
}

/// Nearby actor summary for social crowd flow (max 4 nearest).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NeighborProbe {
    pub active: bool,
    pub rel_pos: Vec3,
    pub rel_vel: Vec3,
    pub facing_yaw: f32,
    pub radius: f32,
    pub affinity: f32, // -1 hostile .. 0 stranger .. +1 friend
}

/// Lightweight world-geometry probe bundle (zero physics-crate coupling).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldProbes {
    pub ground_height: f32,
    pub ground_normal: Vec3,
    pub step_ahead_height: f32,
    pub headroom_m: f32,
    pub gaze_target: Option<Vec3>,
    pub gaze_saliency: f32,
    pub external_impulse_ns: Vec3,
    pub neighbors: [NeighborProbe; 4],
}

impl Default for WorldProbes {
    fn default() -> Self {
        Self {
            ground_height: 0.0,
            ground_normal: Vec3::Y,
            step_ahead_height: 0.0,
            headroom_m: 10.0,
            gaze_target: None,
            gaze_saliency: 0.0,
            external_impulse_ns: Vec3::ZERO,
            neighbors: [NeighborProbe::default(); 4],
        }
    }
}

/// Outbound gameplay / VFX / audio events emitted by motion solvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlowEvent {
    Footstep { foot: u8, world_pos: Vec3, speed: f32 },
    EdgeSpray { edge: u8, world_pos: Vec3, intensity: f32 },
    StrikeImpact { hand_or_foot: u8, world_pos: Vec3, impulse_ns: f32 },
    CraterShockwave { world_pos: Vec3, normal: Vec3, impulse_ns: f32, radius_m: f32 },
}

/// Fixed-capacity zero-alloc event sink populated per tick.
#[derive(Clone, Copy, Debug)]
pub struct EventSink {
    pub events: [Option<FlowEvent>; 8],
    pub len: u8,
}

impl Default for EventSink {
    fn default() -> Self {
        Self::new()
    }
}

impl EventSink {
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { events: [None; 8], len: 0 }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.events = [None; 8];
        self.len = 0;
    }

    #[inline]
    pub fn push(&mut self, event: FlowEvent) -> bool {
        let i = self.len as usize;
        if i >= self.events.len() {
            return false;
        }
        self.events[i] = Some(event);
        self.len += 1;
        true
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &FlowEvent> {
        self.events[..self.len as usize].iter().filter_map(|e| e.as_ref())
    }
}

/// Unified per-actor control & sensing bus entering `FlowEngine::step`.
#[derive(Clone, Copy, Debug)]
pub struct FlowBus {
    pub wish: Wish,
    pub style: StyleVector,
    pub prosody: ProsodyFrame,
    pub probes: WorldProbes,
    pub body_height: f32,
    pub body_mass_kg: f32,
    pub danger: bool,
    pub afloat: bool,
    pub airborne: bool,
    pub down: bool,
}

impl Default for FlowBus {
    fn default() -> Self {
        Self {
            wish: Wish::default(),
            style: StyleVector::default(),
            prosody: ProsodyFrame::default(),
            probes: WorldProbes::default(),
            body_height: 1.75,
            body_mass_kg: 75.0,
            danger: false,
            afloat: false,
            airborne: false,
            down: false,
        }
    }
}
