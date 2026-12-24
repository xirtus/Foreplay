//! Places as they were read off a photograph.

use bevy_math::{Vec2, vec2};

/// Where on the photograph's grid the snout lies, and what to multiply by so
/// that the root of the tail comes to lie at one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Photo {
    pub x: f32,
    pub y: f32,
    pub k: f32,
}

impl Photo {

    pub const fn at(self, x: f32, y: f32) -> Vec2 {
        vec2((x - self.x) * self.k, (y - self.y) * self.k)
    }

    /// From the plan back onto the photograph.
    pub fn back(self, p: Vec2) -> Vec2 {
        p / self.k + vec2(self.x, self.y)
    }
}

/// A line read off a photograph.
macro_rules! line {
    ($photo:expr; $([$x:expr, $y:expr]),* $(,)?) => {
        &[$([($x - $photo.x) * $photo.k, ($y - $photo.y) * $photo.k]),*]
    };
}
