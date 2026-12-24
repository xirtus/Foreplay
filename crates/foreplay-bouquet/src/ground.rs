// SPDX-License-Identifier: MPL-2.0
//! The map things stand on.

use bevy_math::Vec3;
use serde::{Deserialize, Serialize};

/// What the ground is made of at a place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Matter {
    #[default]
    Soil,
    Sand,
    Rock,
    Gravel,
    Snow,
    /// Roads, tracks, trails and floors: nothing grows there unless it says so.
    Way,
}

/// A map. Heights must be the ones people see, after roads were cut and hills were raised.
pub trait Ground: Send + Sync {
    /// The lowest and the highest corner, as x and z.
    fn bounds(&self) -> [[f32; 2]; 2];
    fn height(&self, x: f32, z: f32) -> f32;
    /// Height of still water over this place, or `None` where there is none.
    fn water(&self, _x: f32, _z: f32) -> Option<f32> {
        None
    }
    fn matter(&self, _x: f32, _z: f32) -> Matter {
        Matter::Soil
    }
    /// Metres to the edge of the nearest road, trail or floor. Negative on it.
    fn to_way(&self, _x: f32, _z: f32) -> f32 {
        f32::INFINITY
    }
    fn normal(&self, x: f32, z: f32) -> Vec3 {
        let e = 0.25;
        let dx = self.height(x + e, z) - self.height(x - e, z);
        let dz = self.height(x, z + e) - self.height(x, z - e);
        Vec3::new(-dx, 2.0 * e, -dz).normalize()
    }
    /// Metres under water, negative above it. Dry land with no water near is far above.
    fn depth(&self, x: f32, z: f32) -> f32 {
        self.water(x, z)
            .map_or(f32::NEG_INFINITY, |w| w - self.height(x, z))
    }
}

/// A square of level ground round the origin. For tests.
#[derive(Clone, Copy, Debug)]
pub struct Flat {
    pub half: f32,
}

impl Ground for Flat {
    fn bounds(&self) -> [[f32; 2]; 2] {
        [[-self.half; 2], [self.half; 2]]
    }
    fn height(&self, _x: f32, _z: f32) -> f32 {
        0.0
    }
}
