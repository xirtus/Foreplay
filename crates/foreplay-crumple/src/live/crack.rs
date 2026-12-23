//! Laminated glass: a windscreen cracks long before it goes, and then hangs on in its film.

use super::{Pattern, Wreck};
use bevy_math::Vec3;

/// The frame of a pane may bend this much before the glass does (m).
pub(super) const FRAME: f32 = 0.006;
/// Two blows as near as this make one web (m).
const NEAR: f32 = 0.22;
const MOST: usize = 5;

/// A web of cracks in a windscreen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crack {
    /// Where it was hit, on the car as drawn.
    pub at: Vec3,
    /// How far the cracks run (m).
    pub size: f32,
}

/// Is this a part of laminated glass?
#[must_use]
pub fn laminated(part: &str) -> bool {
    matches!(part, "windscreen" | "windscreen left" | "windscreen right")
}

impl Pattern {
    pub(super) fn is_laminated(&self, body: u32) -> bool {
        self.parts.iter().any(|p| p.body == body && laminated(&p.name))
    }
}

impl Wreck {
    /// Webs of cracks in the windscreen.
    #[must_use]
    pub fn cracks(&self) -> &[Crack] {
        &self.cracks
    }

    /// Crack the windscreen near a point of the car as drawn, as far as `size`.
    pub fn crack(&mut self, at: Vec3, size: f32) {
        let size = size.min(0.9);
        if let Some(c) = self.cracks.iter_mut().find(|c| c.at.distance(at) < NEAR) {
            c.size = c.size.max(size);
        } else if self.cracks.len() < MOST {
            self.cracks.push(Crack { at, size });
        }
    }
}
