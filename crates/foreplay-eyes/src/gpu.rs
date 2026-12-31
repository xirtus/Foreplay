// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The eye for a game's own shader: [`crate::optics`] in WGSL.
//!
//! An [`EyePicture`] holds what is grown, as two square pictures: the iris as
//! it lies behind the cornea, its relief in the fourth channel, and the white
//! round it. [`EYE_WGSL`] bends the view through the clear front on to that
//! iris, so it lies behind the eye's surface and slides as the eye turns.
//!
//! The mesh is [`crate::EyeAnatomy::outer_mesh`]. A shader needs its points in the eye's own
//! frame, in radii of the ball: +x to the nose, +y up, +z where it looks.

use crate::anatomy::EyeAnatomy;
use crate::noise::smoothstep;
use crate::optics::Eye;
use bevy_math::Vec3;

/// `eye_look`, `eye_sun`, `eye_mirror` and what they need.
pub const EYE_WGSL: &str = include_str!("../shaders/eye.wgsl");

/// How far out the picture of the iris reaches, in radii of the iris.
const REACH: f32 = 1.06;
/// Relief that fills the fourth channel, in millimetres.
const RELIEF: f32 = 0.6;

/// An eye as pictures and numbers.
#[derive(Debug, Clone, PartialEq)]
pub struct EyePicture {
    /// Side of the pictures.
    pub size: u32,
    /// Iris, then white: each from the full size down to one texel, four bytes
    /// a texel. The colour is sRGB, the fourth channel is not.
    pub layers: [Vec<Vec<u8>>; 2],
    /// `EyeShape` of the shader.
    pub shape: [[f32; 4]; 4],
}

fn srgb(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.003_130_8 { x * 12.92 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

fn mips(size: u32, texel: impl Fn(f32, f32) -> [f32; 4]) -> Vec<Vec<u8>> {
    if size == 0 {
        return Vec::new();
    }
    let n = size as usize;
    let inv_size = 1.0 / size as f32;
    let mut now: Vec<[f32; 4]> = (0..n * n)
        .map(|k| {
            // Four looks a texel, or the fibres shimmer.
            let mut sum = [0.0; 4];
            for j in 0..4 {
                let (dx, dy) = ((j % 2) as f32 * 0.5 + 0.25, (j / 2) as f32 * 0.5 + 0.25);
                let got = texel(
                    ((k % n) as f32 + dx) * inv_size * 2.0 - 1.0,
                    1.0 - ((k / n) as f32 + dy) * inv_size * 2.0,
                );
                for (s, v) in sum.iter_mut().zip(got) {
                    *s += 0.25 * v;
                }
            }
            sum
        })
        .collect();
    let mut out = Vec::new();
    let mut n = n;
    loop {
        out.push(
            now.iter()
                .flat_map(|t| [srgb(t[0]), srgb(t[1]), srgb(t[2]), t[3].clamp(0.0, 1.0)])
                .map(|v| (v * 255.0 + 0.5) as u8)
                .collect(),
        );
        if n <= 1 {
            return out;
        }
        let half = (n / 2).max(1);
        now = (0..half * half)
            .map(|k| {
                let (gx, gy) = (k % half, k / half);
                let x0 = 2 * gx;
                let x1 = if gx + 1 == half { n } else { x0 + 2 };
                let y0 = 2 * gy;
                let y1 = if gy + 1 == half { n } else { y0 + 2 };
                let inv = 1.0 / ((x1 - x0) * (y1 - y0)) as f32;
                let mut sum = [0.0f32; 4];
                for y in y0..y1 {
                    for x in x0..x1 {
                        for (s, v) in sum.iter_mut().zip(now[y * n + x]) {
                            *s += v;
                        }
                    }
                }
                std::array::from_fn(|c| sum[c] * inv)
            })
            .collect();
        n = half;
    }
}

impl Eye {
    /// The eye for [`EYE_WGSL`]. `size` is a power of two.
    #[must_use]
    pub fn picture(&self, size: u32) -> EyePicture {
        let a: &EyeAnatomy = &self.anatomy;
        let root = a.iris_radius();
        let iris = mips(size, |x, y| {
            let (x, y) = (x * REACH * root, y * REACH * root);
            let (r, th) = (x.hypot(y), y.atan2(x));
            let wavy = 1.0 + 0.02 * (5.0 * th + 1.3).sin() + 0.012 * (11.0 * th + 0.4).sin();
            if r < a.pupil_edge(th) * wavy && a.flap(x, y) <= 0.0 {
                return [0.0025, 0.0016, 0.0014, 0.5];
            }
            let s = self.iris.sample(a.iris_rho(r, th).clamp(0.0, 1.0), a.fibre_angle(r, th));
            let c = s.albedo * s.cavity * s.shade.sqrt() * (1.0 - smoothstep(root, REACH * root, r) * 0.9);
            [c.x, c.y, c.z, 0.5 + s.height / RELIEF]
        });
        let white = mips(size, |x, y| {
            let phi = x.hypot(y).min(1.0) * std::f32::consts::PI;
            let th = y.atan2(x);
            let c = self.sclera.sample_dir(Vec3::new(phi.sin() * th.cos(), phi.sin() * th.sin(), phi.cos()));
            [c.x, c.y, c.z, 1.0]
        });
        let k = a.globe_radius.recip();
        let s = &self.surface;
        EyePicture {
            size,
            layers: [iris, white],
            shape: [
                [a.limbus_radius * k, a.cornea_radius * k, a.cornea_centre_z() * k, a.limbus_z() * k],
                [(a.limbus_z() - a.iris_root_depth) * k, a.iris_bow * k, REACH * root * k, a.limbus_width * k],
                [s.halo.x, s.halo.y, s.halo.z, s.rim_haze],
                [s.iris_sheen, a.pupil_radius * k, RELIEF * k, 0.0],
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AnimalEye;

    #[test]
    fn the_shader_is_valid() {
        let m = naga::front::wgsl::parse_str(EYE_WGSL).unwrap_or_else(|e| panic!("{}", e.emit_to_string(EYE_WGSL)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&m).unwrap();
    }

    #[test]
    fn an_owl_is_yellow_round_a_black_pupil() {
        let p = Eye::animal(AnimalEye::Owl, 1).picture(64);
        assert_eq!(p.layers[0].len(), 7);
        assert_eq!(p.layers[1][6].len(), 4);
        let at = |x: usize, y: usize| &p.layers[0][0][(y * 64 + x) * 4..][..3];
        assert!(at(32, 32).iter().all(|c| *c < 20));
        let gold = at(8, 32);
        assert!(gold[0] > 2 * gold[2], "{gold:?}");
        // The iris lies behind the top of the cornea.
        let [[_, r, z, _], [root, ..], ..] = p.shape;
        assert!(root < z + r);
    }

    #[test]
    fn mips_handles_zero_unit_non_po2_and_po2_sizes() {
        let constant = |_, _| [0.25, 0.5, 0.75, 0.5];
        assert!(mips(0, constant).is_empty());

        let m1 = mips(1, constant);
        assert_eq!(m1.len(), 1);
        assert_eq!(m1[0].len(), 4);

        let m3 = mips(3, |x, y| {
            // Distinct corner values verify odd-size downsampling averages all 9 texels.
            let v = if x > 0.3 && y < -0.3 { 1.0 } else { 0.0 };
            [v, v, v, v]
        });
        assert_eq!(m3.len(), 2);
        assert_eq!(m3[0].len(), 3 * 3 * 4);
        assert_eq!(m3[1].len(), 4);
        assert!(m3[1][3] > 0, "bottom-right odd texel must contribute to 1x1 mip");

        let m64 = mips(64, constant);
        assert_eq!(m64.len(), 7);
        assert_eq!(m64[0].len(), 64 * 64 * 4);
        assert_eq!(m64[6].len(), 4);

        let eye = Eye {
            anatomy: EyeAnatomy::default(),
            iris: crate::IrisMaps::grow(&crate::IrisRecipe::preset(crate::IrisPreset::Blue, 1), 32, 16),
            sclera: crate::ScleraMaps::grow(&crate::ScleraRecipe::default(), 0.51, 32, 16),
            surface: crate::EyeSurface::default(),
        };
        let p0 = eye.picture(0);
        assert_eq!(p0.size, 0);
        assert!(p0.layers[0].is_empty() && p0.layers[1].is_empty());
        let p1 = eye.picture(1);
        assert_eq!(p1.layers[0].len(), 1);
        let p3 = eye.picture(3);
        assert_eq!(p3.layers[0].len(), 2);
    }
}
