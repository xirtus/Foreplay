// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Persona's one skin shader (CPU reference; the GPU path ports this).
//!
//! Shared by every Persona renderer (face portraits, the full-body skin
//! preview, lineups), so a fix to skin lands everywhere at once:
//!
//! * [`chromophore_albedo`]: linear albedo from melanin and blood, a
//!   two-chromophore fit (eumelanin absorbs toward blue, haemoglobin in green).
//! * [`DepthMap`]: orthographic depth maps for key/fill/rim shadows and for
//!   [`ambient_occlusion`] (many directions, cosine weighted per vertex).
//! * [`shade_skin`]: per-channel wrap lighting and per-channel normals (red
//!   light scatters furthest under the skin, so it sees a smoother surface and
//!   softer shadow edges), warm terminator, back-lit translucency for thin
//!   parts, and a two-lobe GGX specular dulled in pores.
//! * [`aces`] / [`encode_srgb`]: tone mapping and output.
//!
//! Detail (pores, microrelief, lines, regional tints) comes from
//! [`crate::face_detail`]; this module only lights a skin point.

#![forbid(unsafe_code)]

use bevy_math::{Mat3, Vec3};

use crate::face_detail::{iris_colour, sclera_colour};
use crate::face_space::{EyeGlobe, IrisColour};

/// Linear skin albedo from melanin (0..~1.6) and blood (0..1).
#[must_use]
pub fn chromophore_albedo(melanin: f32, blood: f32) -> Vec3 {
    let base = Vec3::new(0.95, 0.75, 0.66);
    let mel = Vec3::new(1.6, 1.95, 2.5) * melanin.max(0.0);
    let hb = Vec3::new(0.02, 0.35, 0.3) * blood.max(0.0);
    Vec3::new(
        base.x * (-(mel.x + hb.x)).exp(),
        base.y * (-(mel.y + hb.y)).exp(),
        base.z * (-(mel.z + hb.z)).exp(),
    )
}

/// Maps a 0..1 complexion slider (very fair .. very dark) to chromophore melanin.
#[must_use]
pub fn melanin_from_complexion(c: f32) -> f32 {
    0.08 + 1.2 * c.clamp(0.0, 1.0).powf(1.2)
}

/// An orthographic depth map looking along a direction (for shadows and AO).
#[derive(Debug, Clone)]
pub struct DepthMap {
    basis: Mat3,
    origin: Vec3,
    scale: f32,
    n: usize,
    depth: Vec<f32>,
}

impl DepthMap {
    /// A map seen from `toward_light` (unit vector from the scene to the light),
    /// covering a square of half-size `half` metres around `centre`.
    #[must_use]
    pub fn new(toward_light: Vec3, centre: Vec3, half: f32, res: usize) -> Self {
        let d = -toward_light.normalize_or(Vec3::Y);
        let up = if d.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
        let r = up.cross(d).normalize();
        let u = d.cross(r);
        Self {
            basis: Mat3::from_cols(r, u, d),
            origin: centre,
            scale: res as f32 / (2.0 * half),
            n: res,
            depth: vec![f32::MAX; res * res],
        }
    }

    /// Builds and rasterises in one go.
    #[must_use]
    pub fn build(
        pos: &[Vec3],
        tris: &[[u32; 3]],
        toward_light: Vec3,
        centre: Vec3,
        half: f32,
        res: usize,
    ) -> Self {
        let mut m = Self::new(toward_light, centre, half, res);
        m.raster(pos, tris);
        m
    }

    fn to_map(&self, p: Vec3) -> (f32, f32, f32) {
        let v = self.basis.transpose() * (p - self.origin);
        (
            v.x * self.scale + self.n as f32 * 0.5,
            -v.y * self.scale + self.n as f32 * 0.5,
            v.z,
        )
    }

    /// Adds triangles to the map.
    pub fn raster(&mut self, pos: &[Vec3], tris: &[[u32; 3]]) {
        let pr: Vec<(f32, f32, f32)> = pos.iter().map(|&p| self.to_map(p)).collect();
        let n = self.n;
        for t in tris {
            let (a, b, c) = (pr[t[0] as usize], pr[t[1] as usize], pr[t[2] as usize]);
            let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
            if area.abs() < 1e-12 {
                continue;
            }
            let minx = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
            let maxx = (a.0.max(b.0).max(c.0).ceil().max(0.0) as usize).min(n - 1);
            let miny = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
            let maxy = (a.1.max(b.1).max(c.1).ceil().max(0.0) as usize).min(n - 1);
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let w0 = ((b.0 - px) * (c.1 - py) - (b.1 - py) * (c.0 - px)) / area;
                    let w1 = ((c.0 - px) * (a.1 - py) - (c.1 - py) * (a.0 - px)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let z = w0 * a.2 + w1 * b.2 + w2 * c.2;
                    let i = y * n + x;
                    if z < self.depth[i] {
                        self.depth[i] = z;
                    }
                }
            }
        }
    }

    /// Fraction of a `taps`-texel PCF kernel that sees the light at `p`.
    #[must_use]
    pub fn visibility(&self, p: Vec3, bias: f32, taps: i32) -> f32 {
        let (x, y, z) = self.to_map(p);
        let (xi, yi) = (x as i32, y as i32);
        let mut lit = 0.0;
        let mut tot = 0.0;
        for dy in -taps..=taps {
            for dx in -taps..=taps {
                let (sx, sy) = (xi + dx, yi + dy);
                let w = 1.0 / (1.0 + (dx * dx + dy * dy) as f32 / (taps * taps).max(1) as f32);
                tot += w;
                if sx < 0 || sy < 0 || sx >= self.n as i32 || sy >= self.n as i32 {
                    lit += w;
                    continue;
                }
                if z - bias <= self.depth[sy as usize * self.n + sx as usize] {
                    lit += w;
                }
            }
        }
        lit / tot
    }
}

/// `n` directions spread evenly over the sphere (Fibonacci).
#[must_use]
pub fn sphere_directions(n: usize) -> Vec<Vec3> {
    (0..n)
        .map(|i| {
            let k = i as f32 + 0.5;
            let y = 1.0 - 2.0 * k / n as f32;
            let r = (1.0 - y * y).max(0.0).sqrt();
            let phi = k * 2.399_963;
            Vec3::new(r * phi.cos(), y, r * phi.sin())
        })
        .collect()
}

/// Per-vertex ambient occlusion from `dirs` sphere directions (cosine weighted),
/// for vertices with `active[i]`; the others get 1. Runs on up to 4 threads.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn ambient_occlusion(
    pos: &[Vec3],
    nrm: &[Vec3],
    tris: &[[u32; 3]],
    centre: Vec3,
    half: f32,
    active: &[bool],
    dirs: usize,
    res: usize,
) -> Vec<f32> {
    let dirs = sphere_directions(dirs);
    let chunk = dirs.len().div_ceil(4).max(1);
    let parts: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = dirs
            .chunks(chunk)
            .map(|ds| {
                sc.spawn(move || {
                    let mut vis = vec![0.0_f32; pos.len()];
                    let mut wsum = vec![0.0_f32; pos.len()];
                    for &d in ds {
                        let m = DepthMap::build(pos, tris, d, centre, half, res);
                        for i in 0..pos.len() {
                            if !active.get(i).copied().unwrap_or(false) {
                                continue;
                            }
                            let c = nrm[i].dot(d);
                            if c <= 0.0 {
                                continue;
                            }
                            vis[i] += c * m.visibility(pos[i] + nrm[i] * 0.0006, 0.0015, 1);
                            wsum[i] += c;
                        }
                    }
                    (vis, wsum)
                })
            })
            .collect();
        hs.into_iter().filter_map(|h| h.join().ok()).collect()
    });
    let mut vis = vec![0.0_f32; pos.len()];
    let mut wsum = vec![0.0_f32; pos.len()];
    for (v, w) in parts {
        for i in 0..pos.len() {
            vis[i] += v[i];
            wsum[i] += w[i];
        }
    }
    vis.iter()
        .zip(&wsum)
        .map(|(v, w)| {
            if *w > 0.0 {
                (v / w).clamp(0.0, 1.0)
            } else {
                1.0
            }
        })
        .collect()
}

/// A light for skin.
#[derive(Debug, Clone)]
pub struct SkinLight {
    /// Unit vector from the scene toward the light.
    pub dir: Vec3,
    /// Linear radiance scale.
    pub colour: Vec3,
    /// PCF radius (texels) of the narrow shadow filter; the wide one is 3x.
    pub soft: i32,
    /// Shadow map, if the light casts shadows.
    pub shadow: Option<DepthMap>,
}

impl SkinLight {
    /// (narrow, wide) shadow visibility at `p` with surface normal `n`.
    #[must_use]
    pub fn visibility(&self, p: Vec3, n: Vec3) -> (f32, f32) {
        let Some(m) = &self.shadow else {
            return (1.0, 1.0);
        };
        // Normal offset against acne on grazing surfaces.
        let ps = p + n * (0.0012 + 0.0025 * (1.0 - n.dot(self.dir).abs()));
        (
            m.visibility(ps, 0.0008, self.soft),
            m.visibility(ps, 0.0012, self.soft * 3),
        )
    }
}

/// Portrait lighting: soft key from front-left-above, cool fill, warm rim from behind.
#[must_use]
pub fn portrait_lights() -> Vec<SkinLight> {
    vec![
        SkinLight {
            dir: Vec3::new(-0.55, 0.55, 0.63).normalize(),
            colour: Vec3::new(1.0, 0.97, 0.92) * 1.4,
            soft: 2,
            shadow: None,
        },
        SkinLight {
            dir: Vec3::new(0.75, 0.1, 0.65).normalize(),
            colour: Vec3::new(0.78, 0.84, 1.0) * 0.3,
            soft: 3,
            shadow: None,
        },
        SkinLight {
            dir: Vec3::new(0.55, 0.45, -0.7).normalize(),
            colour: Vec3::new(1.0, 0.9, 0.8) * 0.5,
            soft: 2,
            shadow: None,
        },
    ]
}

/// Sky (ambient) radiance for a normal.
#[must_use]
pub fn studio_sky(n: Vec3) -> Vec3 {
    let t = 0.5 + 0.5 * n.y;
    Vec3::new(0.16, 0.15, 0.15).lerp(Vec3::new(0.36, 0.38, 0.42), t)
}

/// One skin point to light.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinPoint {
    /// World position.
    pub p: Vec3,
    /// Smooth geometric normal.
    pub n: Vec3,
    /// Detail normal (pores, lines); equal to `n` when there is no detail.
    pub nd: Vec3,
    /// Linear albedo.
    pub albedo: Vec3,
    /// GGX roughness of the main lobe.
    pub roughness: f32,
    /// Ambient occlusion 0..1.
    pub ao: f32,
    /// 0..~0.2: how deep in a pore (dulls the specular).
    pub cavity: f32,
    /// 0..1 thinness (ears, nose wings, fingers): back-lit translucency.
    pub thin: f32,
}

/// GGX specular (with Smith G and Schlick F), times N.L.
#[must_use]
pub fn ggx(n: Vec3, v: Vec3, l: Vec3, rough: f32, f0: f32) -> f32 {
    let h = (v + l).normalize_or(n);
    let nh = n.dot(h).max(0.0);
    let nl = n.dot(l).max(0.0);
    let nv = n.dot(v).max(1e-3);
    let a = (rough * rough).max(1e-4);
    let a2 = a * a;
    let d = a2 / (std::f32::consts::PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
    let k = a * 0.5;
    let g = (nl / (nl * (1.0 - k) + k)) * (nv / (nv * (1.0 - k) + k));
    let f = f0 + (1.0 - f0) * (1.0 - v.dot(h).max(0.0)).powi(5);
    d * g * f / (4.0 * nv).max(1e-3) * nl
}

/// Lights a skin point seen from direction `v` (unit, toward the eye).
#[must_use]
pub fn shade_skin(
    s: &SkinPoint,
    v: Vec3,
    lights: &[SkinLight],
    sky: impl Fn(Vec3) -> Vec3,
) -> Vec3 {
    // Red sees the smoothest surface and the widest wrap.
    let mix = Vec3::new(0.35, 0.75, 0.9);
    let wrap = Vec3::new(0.42, 0.2, 0.14);
    let mut diffuse = Vec3::ZERO;
    let mut spec_col = Vec3::ZERO;
    for (li, l) in lights.iter().enumerate() {
        let (sn, sw) = l.visibility(s.p, s.n);
        let sh = Vec3::new(
            sn * 0.25 + sw * 0.75,
            sn * 0.65 + sw * 0.35,
            sn * 0.85 + sw * 0.15,
        );
        let mut e = Vec3::ZERO;
        for c in 0..3 {
            let nc = s.n.lerp(s.nd, mix[c]).normalize_or(s.n);
            e[c] = ((nc.dot(l.dir) + wrap[c]) / (1.0 + wrap[c])).max(0.0) * sh[c];
        }
        diffuse += l.colour * e;
        // Warm glow just past the terminator, and through thin parts lit from behind.
        let nl = s.n.dot(l.dir);
        let term = (((nl + 0.3) / 1.3).max(0.0) - nl.max(0.0)).max(0.0) * sw;
        diffuse += l.colour * Vec3::new(0.5, 0.12, 0.06) * term * if li == 0 { 1.0 } else { 0.5 };
        diffuse += l.colour * Vec3::new(0.7, 0.2, 0.1) * (-nl).max(0.0) * s.thin * sw;
        let lobe = 0.85 * ggx(s.nd, v, l.dir, s.roughness, 0.028)
            + 0.15 * ggx(s.nd, v, l.dir, s.roughness * 0.55, 0.028);
        spec_col += l.colour * lobe * sn;
    }
    let a = s.ao;
    let ambient = sky(s.n) * Vec3::new(a.powf(0.7), a, a.powf(1.2));
    let dull = 1.0 - (s.cavity * 4.0).min(0.6);
    s.albedo * (diffuse + ambient) + spec_col * a.sqrt() * dull
}

fn seg_dist(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
    (a + ab * t - p).length()
}

fn poly_dist(p: Vec3, poly: &[Vec3]) -> f32 {
    poly.windows(2)
        .map(|w| seg_dist(p, w[0], w[1]))
        .fold(f32::MAX, f32::min)
}

/// Lights a point `p` on an eyeball: iris (fibres, crypts, limbal ring),
/// pupil, sclera, the upper lid's shadow, a cornea bulge for the specular,
/// and the tear meniscus along the lower lid.
#[must_use]
pub fn shade_eye(
    eye: &EyeGlobe,
    p: Vec3,
    v: Vec3,
    lights: &[SkinLight],
    sky: impl Fn(Vec3) -> Vec3,
    iris: IrisColour,
    seed: u32,
) -> Vec3 {
    let q = p - eye.centre;
    let d = q.normalize_or(Vec3::Z);
    let g = eye.gaze;
    let ang = d.dot(g).clamp(-1.0, 1.0).acos();
    let iris_ang = (eye.iris_radius / eye.radius).asin();
    let pupil_ang = (eye.pupil_radius / eye.radius).asin();
    let ax = Vec3::Y.cross(g).normalize_or(Vec3::X);
    let ay = g.cross(ax);
    let theta = d.dot(ay).atan2(d.dot(ax));
    let lateral = q - g * q.dot(g);
    let rho_m = lateral.length();
    // Cornea: radius 7.8 mm meeting the globe at the limbus.
    let rc = 0.0078 * (eye.radius / 0.0119);
    let du = poly_dist(p, &eye.upper_margin);
    let dl = poly_dist(p, &eye.lower_margin);
    let lid = (0.18 + 0.82 * (du / 0.0032).clamp(0.0, 1.0).powf(0.8))
        * (0.55 + 0.45 * (dl / 0.0012).clamp(0.0, 1.0));
    let (albedo, nspec) = if ang < iris_ang {
        let rho = ((ang - pupil_ang) / (iris_ang - pupil_ang)).clamp(0.0, 1.0);
        let c = if ang < pupil_ang {
            Vec3::splat(0.004)
        } else {
            iris_colour(rho, theta, iris, seed)
        };
        let hz = (rc * rc - rho_m * rho_m).max(0.0).sqrt();
        (c, (lateral + g * hz).normalize_or(d))
    } else {
        (sclera_colour(q, ang, seed), d)
    };
    let mut lit = Vec3::ZERO;
    let mut spec = Vec3::ZERO;
    for l in lights {
        let (sn, sw) = l.visibility(p, d);
        lit += l.colour * ((d.dot(l.dir) + 0.25) / 1.25).max(0.0) * (sn * 0.6 + sw * 0.4);
        spec += l.colour * ggx(nspec, v, l.dir, 0.06, 0.025) * sn;
    }
    let diffuse = albedo * (lit + sky(d) * 0.8) * lid;
    let r = nspec * (2.0 * nspec.dot(v)) - v;
    let env = 0.02 * (0.5 + 0.5 * r.y).powi(2);
    let meniscus = if dl < 0.0005 {
        (1.0 - dl / 0.0005) * 0.06
    } else {
        0.0
    };
    diffuse + (spec * (0.35 + 0.65 * lid)).min(Vec3::splat(60.0)) + Vec3::splat(env + meniscus)
}

/// ACES filmic tone map (Narkowicz fit).
#[must_use]
pub fn aces(x: Vec3) -> Vec3 {
    let f = |v: f32| ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0);
    Vec3::new(f(x.x), f(x.y), f(x.z))
}

/// Linear 0..1 to an sRGB byte.
#[must_use]
pub fn encode_srgb(v: f32) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 {
        v * 12.92
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn darker_complexion_is_darker_and_warmer() {
        let fair = chromophore_albedo(melanin_from_complexion(0.1), 0.3);
        let deep = chromophore_albedo(melanin_from_complexion(0.9), 0.3);
        assert!(deep.length() < fair.length() * 0.4);
        assert!(deep.x > deep.z * 2.0, "deep skin stays warm: {deep:?}");
    }

    #[test]
    fn shadowed_side_is_red_tinted() {
        // Past the terminator only the scattered (red-heavy) light remains.
        let s = SkinPoint {
            p: Vec3::ZERO,
            n: Vec3::X,
            nd: Vec3::X,
            albedo: Vec3::splat(0.5),
            roughness: 0.45,
            ao: 1.0,
            cavity: 0.0,
            thin: 0.0,
        };
        let lights = [SkinLight {
            dir: Vec3::new(-0.3, 0.0, 1.0).normalize(),
            colour: Vec3::ONE,
            soft: 1,
            shadow: None,
        }];
        let c = shade_skin(&s, Vec3::Z, &lights, |_| Vec3::ZERO);
        assert!(c.x > c.y && c.y >= c.z, "{c:?}");
    }

    #[test]
    fn depth_map_shadows_behind_a_quad() {
        let pos = [
            Vec3::new(-1.0, -1.0, 1.0),
            Vec3::new(1.0, -1.0, 1.0),
            Vec3::new(1.0, 1.0, 1.0),
            Vec3::new(-1.0, 1.0, 1.0),
        ];
        let m = DepthMap::build(&pos, &[[0, 1, 2], [0, 2, 3]], Vec3::Z, Vec3::ZERO, 2.0, 64);
        assert!(m.visibility(Vec3::ZERO, 0.01, 0) < 0.5);
        assert!(m.visibility(Vec3::new(0.0, 0.0, 1.5), 0.01, 0) > 0.5);
    }
}
