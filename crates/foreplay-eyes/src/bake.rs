// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Texture bakes for renderers that draw the eyeball with a generic PBR
//! material (one sphere, one set of maps). They lose the view-dependent
//! cornea parallax but keep the grown iris, the vessels, the limbal ring and
//! a physically ordered occlusion (pupil < iris < sclera).
//!
//! [`UvLayout`] describes the common "front projection" eyeball UV: the gaze
//! axis at `centre`, UV radius growing linearly with the angle from the gaze
//! (azimuthal equidistant), measured by the limbus.

use bevy_math::Vec3;

use crate::anatomy::EyeAnatomy;
use crate::noise::smoothstep;
use crate::optics::Eye;

/// Eyeball UV layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UvLayout {
    /// UV of the gaze axis.
    pub centre: [f32; 2],
    /// UV radius of the limbus.
    pub limbus_uv: f32,
    /// Mirror u (eye-local +X goes to -u).
    pub flip_u: bool,
    /// v grows downward (image rows) when true.
    pub v_down: bool,
}

impl Default for UvLayout {
    fn default() -> Self {
        Self {
            centre: [0.5, 0.5],
            limbus_uv: 0.167,
            flip_u: false,
            v_down: true,
        }
    }
}

impl UvLayout {
    /// UV of a direction from the globe centre.
    #[must_use]
    pub fn uv_of_direction(&self, a: &EyeAnatomy, d: Vec3) -> [f32; 2] {
        let d = d.normalize();
        let limbus_phi = (a.limbus_radius / a.globe_radius).asin();
        let phi = d.z.clamp(-1.0, 1.0).acos();
        let az = d.y.atan2(d.x);
        let r = phi / limbus_phi * self.limbus_uv;
        let (mut x, mut y) = (az.cos() * r, az.sin() * r);
        if self.flip_u {
            x = -x;
        }
        if self.v_down {
            y = -y;
        }
        [self.centre[0] + x, self.centre[1] + y]
    }

    /// Direction from the globe centre for a UV.
    #[must_use]
    pub fn direction_of_uv(&self, a: &EyeAnatomy, uv: [f32; 2]) -> Vec3 {
        let limbus_phi = (a.limbus_radius / a.globe_radius).asin();
        let (mut x, mut y) = (uv[0] - self.centre[0], uv[1] - self.centre[1]);
        if self.flip_u {
            x = -x;
        }
        if self.v_down {
            y = -y;
        }
        let r = x.hypot(y);
        let phi = r / self.limbus_uv * limbus_phi;
        let az = y.atan2(x);
        Vec3::new(phi.sin() * az.cos(), phi.sin() * az.sin(), phi.cos())
    }
}

/// Maps for a generic PBR eyeball.
#[derive(Debug, Clone, PartialEq)]
pub struct EyeTextures {
    /// Square size.
    pub size: u32,
    /// sRGB albedo, RGBA8.
    pub albedo: Vec<u8>,
    /// Tangent-space normal (OpenGL +Y), RGBA8.
    pub normal: Vec<u8>,
    /// Occlusion (R), RGBA8 grey: pupil and the recessed iris see less sky.
    pub occlusion: Vec<u8>,
    /// Roughness (G of a glTF metallic-roughness map), RGBA8.
    pub roughness: Vec<u8>,
}

/// Linear to sRGB byte.
#[must_use]
pub fn srgb8(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let s = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

impl Eye {
    /// Albedo (linear) of the eye seen straight on at a UV, plus occlusion.
    #[must_use]
    pub fn flat_albedo(&self, layout: &UvLayout, uv: [f32; 2]) -> (Vec3, f32, f32) {
        let a = &self.anatomy;
        let d = layout.direction_of_uv(a, uv);
        let (p, _) = a.outer_point(d);
        let r = p.x.hypot(p.y);
        let th = p.y.atan2(p.x);
        let mut sclera = self.sclera.sample_dir(d);
        // Deep in the fornix (under the lids, never seen open) the conjunctiva
        // folds back onto the lid: darker and redder.
        let phi = d.z.clamp(-1.0, 1.0).acos();
        let fornix = smoothstep(1.25, 1.55, phi);
        sclera = sclera.lerp(Vec3::new(0.32, 0.12, 0.10), fornix);
        // The ball turns away from the light and into the socket toward the
        // corners; the upper lid and lashes shade the top of the eye.
        let round = 1.0 - 0.3 * smoothstep(0.5, 1.25, phi);
        let top = self.surface.lid_shadow_top;
        let lid = smoothstep(top, top + 0.43, d.y) * 0.5 + smoothstep(-0.2, -0.55, d.y) * 0.2;
        sclera *= round * (1.0 - 0.6 * lid);
        let lid_occ = 1.0 - 0.6 * lid;
        if d.z < 0.0 || r > a.limbus_radius + a.limbus_width {
            return (sclera, (1.0 - 0.5 * fornix) * lid_occ, 0.0);
        }
        // Seen straight on: pupil, iris out to the limbus, then a narrow
        // dark limbal ring melting into the white over ~0.6 mm.
        let lim = a.limbus_radius;
        let (inside, occ, h) = if r < a.pupil_edge(th) {
            (Vec3::new(0.004, 0.003, 0.003), 0.08, 0.0)
        } else {
            let rho = ((r - a.pupil_edge(th)) / (lim - a.pupil_edge(th))).min(1.0);
            let s = self.iris.sample(rho, th);
            (
                s.albedo * s.shade * (0.45 + 0.55 * s.cavity) * (1.0 - 0.6 * lid),
                0.35 + 0.35 * s.cavity,
                s.height,
            )
        };
        // A small painted catchlight where the lid would hide the real one.
        let inside = match self.surface.catchlight {
            Some((cx, cy, cr)) if r < lim => {
                let k = smoothstep(cr, cr * 0.45, (p.x - cx).hypot(p.y - cy));
                inside.lerp(Vec3::splat(0.9), k)
            }
            _ => inside,
        };
        let ring = smoothstep(lim - 0.45, lim - 0.05, r) * smoothstep(lim + 0.45, lim, r);
        let edge = smoothstep(lim - 0.1, lim + 0.5, r);
        let c = (inside * (1.0 - 0.55 * ring)).lerp(sclera * (1.0 - 0.35 * ring), edge);
        let occ = (occ + (1.0 - occ) * edge) * lid_occ;
        (c, occ, h * (1.0 - edge))
    }

    /// Bake textures in `layout` at `size` x `size`. `socket_ambient` (0..1)
    /// scales the occlusion map by how much sky the socket lets in, for
    /// renderers that have no occlusion of their own around the eye (about
    /// 0.45 for an open eye under a brow).
    #[must_use]
    pub fn bake(&self, layout: &UvLayout, size: u32, socket_ambient: f32) -> EyeTextures {
        let n = (size * size) as usize;
        let mut albedo = vec![0u8; n * 4];
        let mut occlusion = vec![0u8; n * 4];
        let mut roughness = vec![0u8; n * 4];
        let mut height = vec![0.0f32; n];
        for y in 0..size {
            for x in 0..size {
                let uv = [
                    (x as f32 + 0.5) / size as f32,
                    (y as f32 + 0.5) / size as f32,
                ];
                let (c, o, h) = self.flat_albedo(layout, uv);
                let k = (y * size + x) as usize;
                albedo[k * 4..k * 4 + 4].copy_from_slice(&[
                    srgb8(c.x),
                    srgb8(c.y),
                    srgb8(c.z),
                    255,
                ]);
                let ob = ((o * socket_ambient).clamp(0.0, 1.0) * 255.0) as u8;
                occlusion[k * 4..k * 4 + 4].copy_from_slice(&[ob, ob, ob, 255]);
                // A real tear film is sharper than this, but a single-shell PBR
                // eyeball needs a lobe wide enough to show the corneal highlight
                // from small lights.
                let rough = if o < 0.99 { 0.12 } else { 0.24 };
                roughness[k * 4..k * 4 + 4].copy_from_slice(&[255, (rough * 255.0) as u8, 0, 255]);
                height[k] = h;
            }
        }
        // Normal from the iris relief in texel units (mm per texel from the layout).
        let a = &self.anatomy;
        let limbus_phi = (a.limbus_radius / a.globe_radius).asin();
        let mm_per_texel = limbus_phi * a.globe_radius / layout.limbus_uv / size as f32;
        let mut normal = vec![0u8; n * 4];
        let s = size as usize;
        for y in 0..s {
            for x in 0..s {
                let h = |xx: usize, yy: usize| height[yy.min(s - 1) * s + xx.min(s - 1)];
                let dx = (h(x + 1, y) - h(x.saturating_sub(1), y)) / (2.0 * mm_per_texel);
                let dy = (h(x, y + 1) - h(x, y.saturating_sub(1))) / (2.0 * mm_per_texel);
                // Image rows go down; OpenGL normal maps have +Y up.
                let nn = Vec3::new(-dx, dy, 1.0).normalize() * 0.5 + 0.5;
                let k = (y * s + x) * 4;
                normal[k..k + 4].copy_from_slice(&[
                    (nn.x * 255.0) as u8,
                    (nn.y * 255.0) as u8,
                    (nn.z * 255.0) as u8,
                    255,
                ]);
            }
        }
        EyeTextures {
            size,
            albedo,
            normal,
            occlusion,
            roughness,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_round_trips() {
        let a = EyeAnatomy::default();
        let l = UvLayout::default();
        let d = Vec3::new(0.3, -0.2, 0.9).normalize();
        let uv = l.uv_of_direction(&a, d);
        assert!((l.direction_of_uv(&a, uv) - d).length() < 1e-4);
        let limbus = l.uv_of_direction(&a, Vec3::new(a.limbus_radius, 0.0, a.limbus_z()));
        assert!((limbus[0] - 0.5 - 0.167).abs() < 1e-4);
    }
}
