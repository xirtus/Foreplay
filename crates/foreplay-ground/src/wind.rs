// SPDX-License-Identifier: MPL-2.0
//! The wind over the ground, with gusts that travel. Whatever reads the same [`Wind`] feels the
//! same gust at the same place: a tree, the clover under it, leaves in the air.

/// The gusts in a shader: `wind_gust(xz, drift, gusts, span)`.
pub const WIND_WGSL: &str = include_str!("../shaders/wind.wgsl");

/// The wind at one moment. The default is calm.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Wind {
    /// World x and z, in m/s. 2 stirs leaves, 5 is a breeze, 10 bends everything.
    pub velocity: [f32; 2],
    /// 0 is a steady wind, 1 a gusty one.
    pub gusts: f32,
    /// Seconds, for what trembles.
    pub time: f32,
    /// How far the air has moved, in metres. The gusts move with it.
    pub drift: [f32; 2],
}

impl Wind {
    /// Lets `dt` seconds pass. Change the velocity whenever you like: the gusts go on from where
    /// they are.
    pub fn advance(&mut self, dt: f32) {
        self.time += dt;
        self.drift = [self.drift[0] + self.velocity[0] * dt, self.drift[1] + self.velocity[1] * dt];
    }

    /// How hard it pushes at world (x, z), 1 being the average of a wind of 5 m/s. Something
    /// `span` metres wide does not feel gusts smaller than itself.
    #[must_use]
    pub fn push(&self, x: f32, z: f32, span: f32) -> f32 {
        let [vx, vz] = self.velocity;
        (vx * vx + vz * vz) / 25.0 * gust([x, z], self.drift, self.gusts, span)
    }
}

/// `wind_gust` of [`WIND_WGSL`]: the push at a place compared with the average.
#[must_use]
pub fn gust(xz: [f32; 2], drift: [f32; 2], gusts: f32, span: f32) -> f32 {
    let q = [xz[0] - drift[0], xz[1] - drift[1]];
    let g: f32 = [(16.0, 0.50, 11.0), (5.0, 0.50, 47.0), (1.9, 0.60, 0.0), (0.55, 0.25, 31.0)]
        .iter()
        .map(|&(size, weight, shift)| weight * (2.0 - 2.0 * span / size).clamp(0.0, 1.0) * noise(q.map(|v| v / size + shift)))
        .sum();
    (1.0 + 1.3 * gusts * g).max(0.0)
}

/// Smooth noise, -1..1.
fn noise(p: [f32; 2]) -> f32 {
    let corner = |x: i32, z: i32| {
        let s = ((x as u32).wrapping_mul(0x8da6_b343) ^ (z as u32).wrapping_mul(0xd816_3841)).wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let h = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
        ((h >> 22) ^ h) as f32 / 4_294_967_296.0
    };
    let i = p.map(f32::floor);
    let t = [p[0] - i[0], p[1] - i[1]].map(|f| f * f * (3.0 - 2.0 * f));
    let (x, z) = (i[0] as i32, i[1] as i32);
    let row = |z: i32| corner(x, z) + (corner(x + 1, z) - corner(x, z)) * t[0];
    (row(z) + (row(z + 1) - row(z)) * t[1]) * 2.0 - 1.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gusts_average_out_travel_with_the_air_and_pass_over_what_is_wider() {
        let places = |n: usize| (0..n * n).map(move |k| [(k % n) as f32 * 0.93, (k / n) as f32 * 0.93]);
        let spread = |span: f32| {
            let v: Vec<f32> = places(200).map(|p| gust(p, [0.0; 2], 1.0, span)).collect();
            let mean = v.iter().sum::<f32>() / v.len() as f32;
            (mean, (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32).sqrt())
        };
        let (small, tree, forest) = (spread(0.0), spread(4.0), spread(20.0));
        assert!((small.0 - 1.0).abs() < 0.08 && (tree.0 - 1.0).abs() < 0.08, "{small:?} {tree:?}");
        assert!(small.1 > 1.2 * tree.1 && tree.1 > 0.15 && forest.1 < 1e-6, "{small:?} {tree:?} {forest:?}");

        // Two seconds later the same gust is 2 s of wind further on, also when the wind has turned.
        let mut wind = Wind { velocity: [3.0, 4.0], gusts: 1.0, ..Wind::default() };
        let before = wind.push(7.0, 2.0, 0.0);
        wind.advance(1.0);
        wind.velocity = [-4.0, 3.0];
        wind.advance(1.0);
        assert!((wind.push(7.0 - 1.0, 2.0 + 7.0, 0.0) - before).abs() < 1e-3);
        assert_eq!(Wind::default().push(1.0, 1.0, 0.0), 0.0);
    }
}
