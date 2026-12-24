// SPDX-License-Identifier: MPL-2.0
//! Where plants stand. Meadows are patchy: runners creep out in fans, storms tear bare holes.
use crate::rng::{Rng, plane};

/// One plant in its place, on a flat map in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stand {
    pub x: f32,
    pub z: f32,
    pub yaw: f32,
    pub scale: f32,
    /// Which of the grown variants to draw, for any number of them: take it modulo.
    pub variant: u32,
}

/// Plants over `size` metres from `corner`, about `spacing` apart. `cover` is the share of the
/// ground that is grown over, 0 to 1. Neighbouring beds with one seed join without a seam.
#[must_use]
pub fn meadow(seed: u64, corner: [f32; 2], size: [f32; 2], spacing: f32, cover: f32) -> Vec<Stand> {
    let [i0, j0] = corner.map(|c| (c / spacing).floor() as i32);
    let [i1, j1] = [0, 1].map(|k| ((corner[k] + size[k]) / spacing).ceil() as i32);
    let mut out = Vec::new();
    for j in j0..j1 {
        for i in i0..i1 {
            let mut rng = Rng::new(seed).fork(u64::from(i as u32) << 32 | u64::from(j as u32));
            let x = (i as f32 + rng.range(0.05, 0.95)) * spacing;
            let z = (j as f32 + rng.range(0.05, 0.95)) * spacing;
            let s = seed as u32;
            let patch = plane(x * 0.21, z * 0.21, s) * 0.62
                + plane(x * 0.8 + 7.0, z * 0.8, s ^ 77) * 0.26
                + plane(x * 3.1, z * 3.1 + 3.0, s ^ 990) * 0.12;
            // noise crowds round a half: stretched, `cover` comes close to what it says
            let keep = (((patch - 0.5) * 2.4 + cover - 0.5) * 5.0 + 0.5).clamp(0.0, 1.0);
            let inside = x >= corner[0]
                && z >= corner[1]
                && x < corner[0] + size[0]
                && z < corner[1] + size[1];
            let yaw = rng.range(0.0, std::f32::consts::TAU);
            let variant = (rng.next_u64() >> 33) as u32;
            // plants at the rim of a patch are short
            let scale = rng.range(0.78, 1.12) * (0.62 + 0.38 * keep);
            if inside && rng.f() < keep {
                out.push(Stand {
                    x,
                    z,
                    yaw,
                    scale,
                    variant,
                });
            }
        }
    }
    out
}
