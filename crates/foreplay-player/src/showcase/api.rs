// SPDX-License-Identifier: MPL-2.0
//! Shared, renderer-independent controls and world snapshots for playable trials.
use bevy_math::{Quat, Vec3};

/// One tick of held controls. The simulation runs at a fixed 120 Hz.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub struct LabInput {
    /// W/S, forward (+1) or reverse (-1).
    pub forward: f32,
    /// D/A, right (+1) or left (-1).
    pub right: f32,
    /// E/Q, up (+1) or down (-1).
    pub lift: f32,
    /// Space
    pub primary: bool,
    /// F
    pub secondary: bool,
    /// Shift
    pub modifier: bool,
    /// G
    pub interact: bool,
    /// Extra replayable actions, defined in the expedition controller.
    pub buttons: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Box,
    Sphere,
    Ring,
    Hero,
    Rival,
    Car,
    Glider,
    Skater,
    Tree,
    Crystal,
}

/// Right handed, metres, Y up, facing -Z. Size is full extent, not half extent.
/// Rings lie in XY. Box is a solid with a centered pivot.
/// The actor shapes use the origin provided by the trial as their centre.
#[derive(Debug, Clone, Copy)]
pub struct Item {
    pub shape: Shape,
    pub position: Vec3,
    pub size: Vec3,
    pub rotation: Quat,
    pub color: u32,
    pub gesture: Gesture,
    /// Chassis steer, and tire rotation about the rolling axle, in radians.
    pub wheels: [f32; 2],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Gesture {
    #[default]
    Moving,
    Guard,
    Cast,
}

impl Item {
    /// Use 0xRRGGBB color in sRGB.
    pub fn new(shape: Shape, position: Vec3, size: Vec3, color: u32) -> Self {
        Self {
            shape,
            position,
            size,
            color,
            rotation: Quat::IDENTITY,
            gesture: Gesture::Moving,
            wheels: [0.0; 2],
        }
    }

    pub fn gesturing(mut self, gesture: Gesture) -> Self {
        self.gesture = gesture;
        self
    }

    pub fn with_wheels(mut self, steer: f32, spin: f32) -> Self {
        self.wheels = [steer, spin];
        self
    }

    pub fn rotated(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }
}

#[derive(Debug, Clone)]
pub struct LabView {
    pub focus: Vec3,
    /// Camera direction from eye toward focus. Keep nearly horizontal.
    pub forward: Vec3,
    /// Desired chase distance in metres.
    pub distance: f32,
    pub items: Vec<Item>,
    /// One objective, up to 60 characters.
    pub objective: String,
    /// Live status, up to 75 characters.
    pub status: String,
    /// Two normalized HUD bars.
    pub bars: [(&'static str, f32); 2],
    pub completed: bool,
    pub failed: bool,
}

pub trait Trial {
    /// Title and rows of the open field guide, only built while visible.
    fn journal(&self) -> Option<Vec<(String, String)>> {
        None
    }
    /// Signed radians clockwise to the active destination.
    fn bearing(&self) -> Option<f32> {
        None
    }
    /// True on the first terminal simulation step, without building the scene.
    fn finished(&self) -> bool;
    fn step(&mut self, input: LabInput);
    /// Replay controller for the same gameplay path as manual input.
    fn script(&self, tick: u64) -> LabInput;
    /// Snapshot only requested at presentation time.
    fn view(&self) -> LabView;
    fn state_hash(&self) -> u64;
    /// Validate the completed gameplay, returning an outcome summary.
    fn verify(&self) -> Result<String, String>;
}
