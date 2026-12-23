// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How a road lies in the land: its bends, its climbs and dips, and the hills beside it.
//!
//! [`crate::Road`] works in its own frame, `x` across and `z` along. This puts that frame into a
//! rolling landscape, for pictures and tests, until TerrainForge's routes take over. Nothing is
//! ever flat. The same formulas are in shaders/road_light.wgsl (`lie_*`).

/// A road's place in the land. `hills` 0 and `bends` 0 is a flat straight line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lie {
    /// Size of climbs, dips and hillsides; 1 is hilly country.
    pub hills: f32,
    /// How far the road swings from side to side (m).
    pub bends: f32,
    /// Shifts the whole landscape along the road (m).
    pub from: f32,
    /// How far from its middle the road and what is built along it reach (m); the land starts there.
    pub verge: f32,
}

impl Lie {
    pub const FLAT: Lie = Lie { hills: 0.0, bends: 0.0, from: 0.0, verge: 3.6 };

    /// Sideways place of the road's middle at `z`, and how fast that moves.
    #[must_use]
    pub fn middle(&self, z: f32) -> (f32, f32) {
        let t = z + self.from;
        let x = |t: f32| (t * 0.085).sin() + 0.35 * (t * 0.19 + 1.0).sin();
        let dx = 0.085 * (t * 0.085).cos() + 0.35 * 0.19 * (t * 0.19 + 1.0).cos();
        (self.bends * (x(t) - x(self.from)), self.bends * dx)
    }

    /// Height of the land (m) at `u` across from the road's middle and `z` along.
    #[must_use]
    pub fn height(&self, u: f32, z: f32) -> f32 {
        if self.hills == 0.0 {
            return 0.0;
        }
        let t = z + self.from;
        // the road itself: long climbs, a dip now and then, tilted into its bends
        let road = 1.25 * (t * 0.125).sin() + 0.16 * (t * 0.47 + 2.0).sin();
        let turn = -self.bends * (0.085 * 0.085 * (t * 0.085).sin() + 0.35 * 0.19 * 0.19 * (t * 0.19 + 1.0).sin());
        let tilt = (turn * 1.6).clamp(-0.06, 0.06) * u.clamp(-self.verge, self.verge);
        // the land beside it: up on one side, down on the other
        let far = ((u.abs() - self.verge) / 9.0).clamp(0.0, 1.0);
        let far = far * far * (3.0 - 2.0 * far);
        let land = 1.5 * (u * 0.10 + t * 0.06 + 0.6).sin() + 0.7 * (u * 0.17 - t * 0.14).sin() + 0.25 * (u * 0.41 + 1.3).sin() * (t * 0.36).sin();
        self.hills * (road + tilt + far * land)
    }

    /// From the road's frame to the world: `(x, height of the land, z)`.
    #[must_use]
    pub fn place(&self, u: f32, z: f32) -> [f32; 3] {
        let (mid, slant) = self.middle(z);
        // a slanting road is as wide as a straight one
        [mid + u * (1.0 + slant * slant).sqrt(), self.height(u, z), z]
    }
}
