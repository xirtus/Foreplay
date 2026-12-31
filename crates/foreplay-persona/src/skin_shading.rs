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

/// Widest filter with its weights at hand.
const KERNEL_MOST: i32 = 24;

/// Weights of a PCF filter, row by row, and their sum.
fn pcf_kernel(taps: usize) -> &'static (Vec<f32>, f32) {
    static KERNELS: std::sync::LazyLock<Vec<(Vec<f32>, f32)>> = std::sync::LazyLock::new(|| {
        (0..=KERNEL_MOST)
            .map(|t| {
                let at = |dx: i32, dy: i32| 1.0 / (1.0 + (dx * dx + dy * dy) as f32 / (t * t).max(1) as f32);
                let w: Vec<f32> = (-t..=t).flat_map(|dy| (-t..=t).map(move |dx| at(dx, dy))).collect();
                let total = w.iter().sum();
                (w, total)
            })
            .collect()
    });
    &KERNELS[taps]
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
        let z = z - bias;
        let side = (2 * taps + 1) as usize;
        let n = self.n as i32;
        if xi >= taps && yi >= taps && xi + taps < n && yi + taps < n && taps <= KERNEL_MOST {
            // All inside the map: whole rows, eight texels at a time.
            let (weights, total) = pcf_kernel(taps as usize);
            let left = (xi - taps) as usize;
            let mut lanes = [0.0_f32; 8];
            let mut lit = 0.0;
            for (row, w) in weights.chunks_exact(side).enumerate() {
                let at = (yi - taps) as usize + row;
                let d = &self.depth[at * self.n + left..][..side];
                let (d8, w8) = (d.chunks_exact(8), w.chunks_exact(8));
                for (d, w) in d8.remainder().iter().zip(w8.remainder()) {
                    lit += if z <= *d { *w } else { 0.0 };
                }
                for (d, w) in d8.zip(w8) {
                    for k in 0..8 {
                        lanes[k] += if z <= d[k] { w[k] } else { 0.0 };
                    }
                }
            }
            return ((lit + lanes.iter().sum::<f32>()) / total).min(1.0);
        }
        let mut lit = 0.0;
        let mut tot = 0.0;
        for dy in -taps..=taps {
            for dx in -taps..=taps {
                let (sx, sy) = (xi + dx, yi + dy);
                let w = 1.0 / (1.0 + (dx * dx + dy * dy) as f32 / (taps * taps).max(1) as f32);
                tot += w;
                if sx < 0 || sy < 0 || sx >= n || sy >= n || z <= self.depth[sy as usize * self.n + sx as usize] {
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
    /// Extra mirror colour of pearl or glitter on the skin ([`crate::makeup::Finish`]).
    pub pearl: Vec3,
    /// How the flake at this point is tilted off the skin.
    pub tilt: Vec3,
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
    let wrap = Vec3::new(0.34, 0.2, 0.15);
    let mut diffuse = Vec3::ZERO;
    let mut spec_col = Vec3::ZERO;
    // The film of oil fills the finest relief, so the shine runs smoother than the skin.
    let gloss = s.n.lerp(s.nd, 0.6).normalize_or(s.n);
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
        diffuse += l.colour * Vec3::new(0.12, 0.05, 0.03) * term * if li == 0 { 1.0 } else { 0.5 };
        diffuse += l.colour * Vec3::new(0.45, 0.15, 0.08) * (-nl).max(0.0) * s.thin * sw;
        let lobe = 0.8 * ggx(gloss, v, l.dir, s.roughness, 0.028)
            + 0.5 * ggx(gloss, v, l.dir, s.roughness * 0.55, 0.028);
        spec_col += l.colour * lobe * sn;
        if s.pearl != Vec3::ZERO {
            let flake = (gloss + s.tilt).normalize_or(gloss);
            spec_col += s.pearl * l.colour * ggx(flake, v, l.dir, 0.42, 0.9) * sn;
        }
    }
    let a = s.ao;
    let ambient = sky(s.n) * Vec3::new(a.powf(0.7), a, a.powf(1.2));
    let dull = 1.0 - (s.cavity * 4.0).min(0.6);
    // Folds and nostrils stay dark: scattered light reaches them less too.
    let fold = Vec3::new(a.powf(0.45), a.powf(0.65), a.powf(0.7));
    s.albedo * (diffuse * fold + ambient) + spec_col * a.sqrt() * dull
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

fn refract(i: Vec3, n: Vec3, eta: f32) -> Option<Vec3> {
    let c = -n.dot(i);
    let k = 1.0 - eta * eta * (1.0 - c * c);
    (k >= 0.0).then(|| i * eta + n * (eta * c - k.sqrt()))
}

/// Where a view ray through the cornea lands on the iris plane.
struct IrisHit {
    /// Distance from the gaze axis on the iris plane, metres.
    rho_m: f32,
    /// Angle around the gaze axis.
    theta: f32,
    /// Unit lateral direction of the hit point.
    dir: Vec3,
}

/// Refracts the view ray at the cornea (n = 1.376) and follows it through
/// the anterior chamber to the iris plane, recessed ~2.6 mm behind the
/// cornea's apex, so the iris shifts with the view (parallax) and the pupil
/// looks deep instead of painted on the globe.
fn iris_hit(
    eye: &EyeGlobe,
    p: Vec3,
    v: Vec3,
    n_cornea: Vec3,
    ax: Vec3,
    ay: Vec3,
) -> Option<IrisHit> {
    let g = eye.gaze;
    let scale = eye.radius / 0.0119;
    let z_iris = (eye.radius * eye.radius - eye.iris_radius * eye.iris_radius).sqrt();
    let q = p - eye.centre;
    let rr = ((q - g * q.dot(g)).length() / eye.iris_radius).min(1.0);
    let acd = 0.0026 * scale;
    let s = p + g * (z_iris + acd * (1.0 - rr * rr) - q.dot(g));
    let t = refract(-v, n_cornea, 1.0 / 1.376)?;
    let down = -t.dot(g);
    if down <= 1e-4 {
        return None;
    }
    let h = s + t * (((s - eye.centre).dot(g) - z_iris) / down) - eye.centre;
    let lat = h - g * h.dot(g);
    let rho_m = lat.length();
    let dir = lat / rho_m.max(1e-9);
    Some(IrisHit {
        rho_m,
        theta: dir.dot(ay).atan2(dir.dot(ax)),
        dir,
    })
}

/// Lights a point `p` on an eyeball: iris (fibres, crypts, limbal ring) seen
/// through a refracting cornea, pupil, sclera, the upper lid's shadow, the
/// cornea's specular, light focused by the cornea onto the far side of the
/// iris, the wet tear film over the sclera and the tear meniscus along the
/// lower lid.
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
    let p = eye_surface_point(eye, p, v);
    let lids = eye_lid_distances(eye, p);
    // The shared grown eye unless the classic one is asked for.
    static CLASSIC_EYES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let classic_eyes = *CLASSIC_EYES.get_or_init(|| {
        std::env::var("FOREPLAY_PERSONA_EYES").as_deref() == Ok("classic")
    });
    if classic_eyes {
        return shade_eye_with(eye, p, v, &lids, lights, sky, iris, seed);
    }
    shade_eye_grown(eye, p, v, &lids, lights, sky, iris, seed)
}

/// The point of the true globe seen through mesh point `p` (view direction
/// `v`, toward the camera). Toward the lids the eyeball mesh bulges off the
/// sphere and, seen at an angle, its rings fold into terraces; shading from
/// the mesh point would print those folds as bands on the white.
#[must_use]
pub fn eye_surface_point(eye: &EyeGlobe, p: Vec3, v: Vec3) -> Vec3 {
    let c = eye.centre;
    let r = eye.radius;
    // Ray p - v t; nearest approach to the centre.
    let t0 = (c - p).dot(-v);
    let q = p - v * t0;
    let h2 = (q - c).length_squared();
    // Past the silhouette (the mesh's bulge into the corners) the mesh
    // point is all there is; fade to it over the last 0.3 mm so there is
    // no seam.
    let h = h2.sqrt();
    let on = if h < r { p - v * (t0 - (r * r - h2).sqrt()) } else { c + (q - c) / h.max(1e-9) * r };
    let k = ((r - h) / 0.0003).clamp(0.0, 1.0);
    p + (on - p) * k
}

/// Distances (metres) from a point on the eyeball to the lid margins and
/// the eye corners; the GPU gets them per vertex instead of walking the
/// margin polylines per pixel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeLidDistances {
    /// To the upper lid margin.
    pub upper: f32,
    /// To the lower lid margin.
    pub lower: f32,
    /// To the inner corner (caruncle side).
    pub inner: f32,
    /// To the outer corner.
    pub outer: f32,
}

/// Measures [`EyeLidDistances`] for `p`.
#[must_use]
pub fn eye_lid_distances(eye: &EyeGlobe, p: Vec3) -> EyeLidDistances {
    let ax = Vec3::Y.cross(eye.gaze).normalize_or(Vec3::X);
    // The corners are the margin points furthest along the eye's width
    // (the margins' end points need not be the tips once lids are reshaped).
    let along = |e: &Vec3| (*e - eye.centre).dot(ax) * eye.side;
    let margin = eye.upper_margin.iter().chain(&eye.lower_margin);
    let inner_tip = margin.clone().min_by(|a, b| along(a).total_cmp(&along(b)));
    let outer_tip = margin.max_by(|a, b| along(a).total_cmp(&along(b)));
    let inner = inner_tip.map_or(f32::MAX, |e| (p - *e).length());
    let outer = outer_tip.map_or(f32::MAX, |e| (p - *e).length());
    EyeLidDistances {
        upper: poly_dist(p, &eye.upper_margin),
        lower: poly_dist(p, &eye.lower_margin),
        inner,
        outer,
    }
}

/// [`shade_eye`] with the lid distances given (mirrors the WGSL `shade_eye`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn shade_eye_with(
    eye: &EyeGlobe,
    p: Vec3,
    v: Vec3,
    lids: &EyeLidDistances,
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
    let (du, dl) = (lids.upper, lids.lower);
    let lid = (0.18 + 0.82 * (du / 0.0032).clamp(0.0, 1.0).powf(0.8))
        * (0.55 + 0.45 * (dl / 0.0012).clamp(0.0, 1.0));
    let on_cornea = ang < iris_ang * 1.04;
    let nspec = if on_cornea {
        let hz = (rc * rc - rho_m * rho_m).max(0.0).sqrt();
        (lateral + g * hz).normalize_or(d)
    } else {
        d
    };
    let hit = if on_cornea {
        iris_hit(eye, p, v, nspec, ax, ay)
    } else {
        None
    };
    // What lies under the surface: pupil, iris, or the limbal ring / sclera
    // seen through the clear edge of the cornea.
    let (albedo, iris_dir) = match &hit {
        Some(h) if h.rho_m < eye.pupil_radius => (Vec3::splat(0.004), Some(h.dir)),
        Some(h) if h.rho_m < eye.iris_radius => {
            let rho = (h.rho_m - eye.pupil_radius) / (eye.iris_radius - eye.pupil_radius);
            (iris_colour(rho, h.theta, iris, seed), Some(h.dir))
        }
        // Just past the iris: the dark limbal ring fading into sclera seen
        // through the clear rim of the cornea.
        Some(h) if h.rho_m < eye.iris_radius * 1.08 => {
            let t = (h.rho_m / eye.iris_radius - 1.0) / 0.08;
            let ring = iris_colour(1.0, h.theta, iris, seed) * 0.5;
            (ring.lerp(sclera_colour(q, ang, seed), t * t), Some(h.dir))
        }
        Some(_) => (sclera_colour(q, ang, seed), None),
        None if ang < pupil_ang => (Vec3::splat(0.004), None),
        None if ang < iris_ang => {
            let rho = ((ang - pupil_ang) / (iris_ang - pupil_ang)).clamp(0.0, 1.0);
            (iris_colour(rho, theta, iris, seed), None)
        }
        None => (sclera_colour(q, ang, seed), None),
    };
    // Inner corner: the pink, wet caruncle; both corners sit deeper in the
    // socket and get less light.
    let (inner, outer) = (lids.inner, lids.outer);
    let caruncle = 1.0 - (inner / 0.003).clamp(0.0, 1.0);
    let albedo = albedo.lerp(
        Vec3::new(0.55, 0.26, 0.24),
        caruncle * caruncle * (3.0 - 2.0 * caruncle),
    );
    let corner_ao = 0.45 + 0.55 * (inner.min(outer) / 0.005).clamp(0.0, 1.0).sqrt();
    let lid = lid * corner_ao;
    let mut lit = Vec3::ZERO;
    let mut spec = Vec3::ZERO;
    for l in lights {
        let (sn, sw) = l.visibility(p, d);
        let vis = sn * 0.6 + sw * 0.4;
        if let Some(dir) = iris_dir {
            // The iris faces along the gaze; the cornea focuses light onto
            // the side of the iris away from the light (the bright crescent).
            let lat = l.dir - g * l.dir.dot(g);
            let focus = (-dir.dot(lat.normalize_or(Vec3::ZERO))).max(0.0).powi(2) * lat.length();
            let wrap = ((g.dot(l.dir) + 0.4) / 1.4).max(0.0);
            lit += l.colour * wrap * (1.0 + 1.6 * focus) * vis;
        } else {
            lit += l.colour * ((d.dot(l.dir) + 0.25) / 1.25).max(0.0) * vis;
        }
        // Tear film: a sharp, wet highlight over cornea and sclera alike.
        spec += l.colour * ggx(nspec, v, l.dir, 0.05, 0.025) * sn;
    }
    let diffuse = albedo * (lit + sky(if iris_dir.is_some() { g } else { d }) * 0.8) * lid;
    let r = nspec * (2.0 * nspec.dot(v)) - v;
    let env = 0.02 * (0.5 + 0.5 * r.y).powi(2);
    // Tear meniscus: a thin wet bead along the lower lid that catches the
    // key light as a bright line (its surface tilts up toward the viewer).
    let meniscus = if dl < 0.0006 {
        let w = 1.0 - dl / 0.0006;
        let nm = (d * 0.5 + Vec3::Y * 0.8 + v * 0.3).normalize();
        let mut m = 0.04 * w;
        for l in lights {
            m += l.colour.max_element() * ggx(nm, v, l.dir, 0.08, 0.025) * w * 0.25;
        }
        m.min(4.0)
    } else {
        0.0
    };
    diffuse + (spec * (0.35 + 0.65 * lid)).min(Vec3::splat(60.0)) + Vec3::splat(env + meniscus)
}

/// Lights a point inside the mouth: teeth (ivory enamel, translucent at the
/// incisal edge, wet specular), gums, tongue and the cavity walls. `edge` is
/// [`crate::mouth::MouthMesh::edge`]; `ao` the geometric occlusion. Light
/// from outside fades with depth behind the lips
/// ([`crate::mouth::mouth_depth`]), so molars and the throat fall dark the way
/// they do in photographs instead of glowing.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn shade_mouth(
    mat: crate::mouth::MouthMaterial,
    p: Vec3,
    n: Vec3,
    v: Vec3,
    rest_cm: Vec3,
    edge: f32,
    ao: f32,
    lights: &[SkinLight],
    sky: impl Fn(Vec3) -> Vec3,
) -> Vec3 {
    shade_mouth_tinted(mat, p, n, v, rest_cm, edge, ao, lights, sky, Vec3::ONE)
}

/// [`shade_mouth`] with the surface's own colour multiplied by `tint`
/// ([`crate::person_looks::TeethLook::enamel`]).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn shade_mouth_tinted(
    mat: crate::mouth::MouthMaterial,
    p: Vec3,
    n: Vec3,
    v: Vec3,
    rest_cm: Vec3,
    edge: f32,
    ao: f32,
    lights: &[SkinLight],
    sky: impl Fn(Vec3) -> Vec3,
    tint: Vec3,
) -> Vec3 {
    use crate::mouth::MouthMaterial as M;
    let grain = crate::face_detail::fbm(rest_cm * 9.0, 2, 0x7ee7);
    let (albedo, rough, wrap) = match mat {
        M::Enamel => {
            // Ivory body; the thin incisal edge lets the dark mouth show
            // through as a grey-blue band; faint vertical perikymata.
            let body = Vec3::new(0.68, 0.64, 0.55) * (1.0 + 0.03 * grain);
            let clear = Vec3::new(0.42, 0.44, 0.48);
            let t = 1.0 - ((edge - 0.02) / 0.08).clamp(0.0, 1.0);
            // Necks are yellower (dentine shows through thinner enamel).
            let neck = ((edge - 0.8) / 0.2).clamp(0.0, 1.0);
            let c = body
                .lerp(Vec3::new(0.62, 0.55, 0.42), neck * 0.35)
                .lerp(clear, t * t * 0.5);
            (c, 0.16, 0.15)
        }
        M::Gum => (
            Vec3::new(0.52, 0.18, 0.17) * (1.0 + 0.08 * grain),
            0.28,
            0.5,
        ),
        M::Tongue => {
            let papillae = crate::face_detail::fbm(rest_cm * 30.0, 2, 0x70e9);
            (
                Vec3::new(0.55, 0.22, 0.22) * (0.9 + 0.15 * papillae),
                0.42,
                0.5,
            )
        }
        M::Cavity => (Vec3::new(0.3, 0.07, 0.07), 0.3, 0.5),
    };
    let albedo = albedo * tint;
    let depth = crate::mouth::mouth_depth(rest_cm);
    // Direct light is already blocked by the shadow maps; depth stands in
    // for the light lost bouncing around inside the mouth.
    let reach = 1.0 - 0.92 * depth;
    let mut diffuse = Vec3::ZERO;
    let mut spec = Vec3::ZERO;
    for l in lights {
        let (sharp, wide) = l.visibility(p, n);
        let vis = (sharp * 0.7 + wide * 0.3) * reach;
        let ndl = n.dot(l.dir);
        diffuse += l.colour * ((ndl + wrap) / (1.0 + wrap)).max(0.0) * vis;
        spec += l.colour * ggx(n, v, l.dir, rough, 0.045) * sharp * reach;
    }
    let ambient = sky(n) * (1.0 - 0.97 * depth) * ao.clamp(0.0, 1.0).sqrt();
    // What came in through the lips keeps bouncing between wet red walls: an
    // open mouth is deep red with the tongue in sight, never a black hole.
    let bounced = sky(v) * Vec3::new(1.0, 0.62, 0.56) * (0.6 * (1.0 - 0.72 * depth));
    // The front of a raised tongue stands between two white rows of teeth.
    let bounced = if mat == M::Tongue { bounced * (1.0 + 2.2 * (1.0 - depth).powi(2)) } else { bounced };
    albedo * (diffuse + ambient + bounced) + spec.min(Vec3::splat(40.0))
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
            pearl: Vec3::ZERO,
            tilt: Vec3::ZERO,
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

/// The shared procedural eye ([`foreplay_eyes`]) for an [`IrisColour`] and
/// seed, grown once and cached.
#[must_use]
pub fn grown_eye(eye: &EyeGlobe, iris: IrisColour, seed: u32) -> std::sync::Arc<foreplay_eyes::Eye> {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex, OnceLock};
    type Key = (u8, u32, u32, u32, u32, [u32; 18], bool);
    static CACHE: OnceLock<Mutex<HashMap<Key, Arc<foreplay_eyes::Eye>>>> = OnceLock::new();
    let mm = |m: f32| (m * 1000.0 * 64.0).round() as u32;
    // The two sides are the same eye unless they were given other colours.
    let odd = eye.look.colour[0] != eye.look.colour[1] && eye.side < 0.0;
    let key = (iris as u8, seed, mm(eye.radius), mm(eye.iris_radius), mm(eye.pupil_radius), eye.look.key(), odd);
    let mut map = CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock().expect("eye cache");
    // Someone turning an eye dial passes hundreds of eyes nobody needs again.
    if map.len() > 256 && !map.contains_key(&key) {
        map.clear();
    }
    map.entry(key)
        .or_insert_with(|| {
            let mut r = eye.look.recipe(eye.side, iris, seed);
            let mut a = r.anatomy.scaled_to(eye.radius * 1000.0);
            a.limbus_radius = eye.iris_radius * 1000.0;
            a.pupil_radius = eye
                .look
                .affect
                .pupil_radius(eye.pupil_radius * 1000.0, a.globe_radius);
            r.anatomy = a;
            let mut built = foreplay_eyes::Eye::new(a, &r.iris, &r.sclera);
            eye.look.apply_surface(&mut built.surface);
            Arc::new(built)
        })
        .clone()
}

/// Lights a point on an eyeball with the shared procedural eye
/// ([`foreplay_eyes`]): grown iris relief seen through a two-surface cornea,
/// caustics, limbal ring, vessels, tear film. The face supplies the lid
/// shadow (from [`EyeLidDistances`]), light shadows and the sky; the
/// caruncle and tear meniscus stay as in [`shade_eye_with`].
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn shade_eye_grown(
    eye: &EyeGlobe,
    p: Vec3,
    v: Vec3,
    _lids: &EyeLidDistances,
    lights: &[SkinLight],
    sky: impl Fn(Vec3) -> Vec3,
    iris: IrisColour,
    seed: u32,
) -> Vec3 {
    let grown = grown_eye(eye, iris, seed);
    let p = eye_surface_point(eye, p, v);
    let lids = &eye_lid_distances(eye, p);
    let g = eye.gaze;
    let ax = Vec3::Y.cross(g).normalize_or(Vec3::X);
    let ay = g.cross(ax);
    let to_local = |w: Vec3| Vec3::new(w.dot(ax), w.dot(ay), w.dot(g));
    let to_world = |l: Vec3| ax * l.x + ay * l.y + g * l.z;
    let d = (p - eye.centre).normalize_or(g);
    let (du, dl) = (lids.upper, lids.lower);
    // The upper lid and lashes throw a soft shadow ~4 mm down the eye.
    let lid = (0.25 + 0.75 * smoothstep01(du / 0.0035).powf(0.9))
        * (0.55 + 0.45 * (dl / 0.0012).clamp(0.0, 1.0));
    let (inner, outer) = (lids.inner, lids.outer);
    let corner_ao = 0.65 + 0.35 * (inner.min(outer) / 0.004).clamp(0.0, 1.0).sqrt();
    let lid = lid * corner_ao;
    struct Around<'a, F: Fn(Vec3) -> Vec3> {
        sky: &'a F,
        to_world: &'a dyn Fn(Vec3) -> Vec3,
        lights: Vec<(Vec3, f32)>,
        windows: Vec<(Vec3, Vec3)>,
        lid: f32,
    }
    impl<F: Fn(Vec3) -> Vec3> foreplay_eyes::Surroundings for Around<'_, F> {
        fn sky(&self, dir: Vec3) -> Vec3 {
            // Each key light is a softbox: the wet eye mirrors a bright
            // window with soft edges, not a pin-point.
            let mut c = (self.sky)((self.to_world)(dir));
            for (w, col) in &self.windows {
                let wx = Vec3::Y.cross(*w).normalize_or(Vec3::X);
                let wy = w.cross(wx);
                if dir.dot(*w) > 0.0 {
                    let (x, y) = (dir.dot(wx).abs(), dir.dot(wy).abs());
                    let k = smoothstep01((0.3 - x) / 0.06) * smoothstep01((0.2 - y) / 0.05);
                    c += *col * (9.0 * k);
                }
            }
            c
        }
        fn visibility(&self, _p: Vec3, dir: Vec3) -> f32 {
            for (ld, vis) in &self.lights {
                if ld.dot(dir) > 0.97 {
                    return vis * (0.15 + 0.85 * self.lid);
                }
            }
            // Reflections: the face hides most of the sky around the eye.
            0.55 * self.lid
        }
        fn irradiance(&self, _p: Vec3, n: Vec3) -> Vec3 {
            // Light reaching the eye has bounced off the face and lids:
            // warm, not the open sky's blue.
            let s = (self.sky)((self.to_world)(n));
            let lum = s.dot(Vec3::new(0.2126, 0.7152, 0.0722));
            Vec3::new(1.04, 0.97, 0.9) * lum * 1.5 * self.lid
        }
    }
    // Rigs that sample one softbox as several small lights would print a
    // constellation of pin-point glints on the cornea: the eye sees them as
    // one source, so merge near-parallel lights into a single wider one.
    let mut local_lights: Vec<foreplay_eyes::EyeLight> = Vec::new();
    for l in lights {
        let dir = to_local(l.dir);
        match local_lights.iter_mut().find(|e| e.dir.dot(dir) > 0.95) {
            Some(e) => {
                let w0 = e.colour.element_sum();
                let w1 = l.colour.element_sum();
                let mixed = (e.dir * w0 + dir * w1).normalize();
                let spread = e.size.max(mixed.dot(dir).clamp(-1.0, 1.0).acos());
                e.dir = mixed;
                e.colour += l.colour;
                e.size = spread.max(e.dir.dot(dir).clamp(-1.0, 1.0).acos());
            }
            None => local_lights.push(foreplay_eyes::EyeLight { dir, colour: l.colour, size: 0.05 }),
        }
    }
    // Softboxes sampled as many small lights count as the one they are.
    let brightest = local_lights.iter().map(|l| l.colour.max_element()).fold(0.0, f32::max);
    let around = Around {
        sky: &sky,
        to_world: &to_world,
        lights: lights
            .iter()
            .map(|l| {
                let (sn, sw) = l.visibility(p, d);
                (to_local(l.dir), sn * 0.6 + sw * 0.4)
            })
            .collect(),
        windows: local_lights
            .iter()
            .filter(|l| l.colour.max_element() > 0.6 * brightest)
            .map(|l| (l.dir, l.colour))
            .collect(),
        lid,
    };
    let s = 1000.0;
    let pl = to_local(p - eye.centre) * s;
    let vl = to_local(v);
    let on_globe = to_local(d) * (eye.radius * s);
    // Over the iris the mesh hugs the true globe, so trace the real view
    // ray (a faceted mesh would bend the limbus into lobes); toward the lid
    // margins, where the mesh bulges off the sphere, slide the ray smoothly
    // onto the matching globe point so there is no seam.
    let phi = to_local(d).z.clamp(-1.0, 1.0).acos();
    let limbus_phi = (eye.iris_radius / eye.radius).clamp(0.0, 1.0).asin();
    let slide = smoothstep01((phi - limbus_phi - 0.08) / 0.45);
    let start = pl + (on_globe - pl) * slide;
    // Trace the real view ray through the true globe and cornea first (the
    // faceted mesh would otherwise bend the limbus into lobes); only where it
    // misses near the lid margins, aim at the matching point on the globe.
    let Some(hit) = grown
        .trace(start + vl * 40.0, -vl, &around, &local_lights)
        .or_else(|| grown.trace(on_globe + vl * 40.0, -vl, &around, &local_lights))
    else {
        return shade_eye_with(eye, p, v, lids, lights, sky, iris, seed);
    };
    // Under the lids and in the corners, what little light arrives has already
    // bounced off skin, so the shade there is red-brown and deep.
    let open = smoothstep01((du / 0.0045).min(0.45 + dl / 0.003))
        * (0.3 + 0.7 * (outer.min(inner) / 0.009).clamp(0.0, 1.0));
    let white = smoothstep01((phi - limbus_phi + 0.05) / 0.06);
    // Lids and lashes shade the iris most of all, so it reads deep, not lit.
    let deep = Vec3::new(0.95, 0.8, 0.86) * (0.75 + 0.25 * smoothstep01(du / 0.006));
    let mut c = hit.radiance
        * Vec3::new(0.42, 0.24, 0.19).lerp(Vec3::ONE, open)
        * deep.lerp(Vec3::new(0.86, 0.73, 0.69), white);
    // Inner corner caruncle (pink, wet) as in the classic shader.
    // From the corner tip, the plica and caruncle: pink, moist tissue that
    // fills the inner corner, with a soft wet sheen.
    let k = smoothstep01(1.25 - inner / 0.0034);
    if k > 0.0 {
        let mut lit = Vec3::ZERO;
        let mut wet = Vec3::ZERO;
        let nc = (d + v * 0.6).normalize();
        for l in lights {
            lit += l.colour * ((d.dot(l.dir) + 0.4) / 1.4).max(0.0);
            wet += l.colour * ggx(nc, v, l.dir, 0.18, 0.025) * 0.5;
        }
        let tissue = Vec3::new(0.40, 0.14, 0.13) * (lit * 0.36 + sky(d) * 0.45) + wet * 0.6;
        c = c.lerp(tissue, k);
    }
    // Tear meniscus along the lower lid: a thin continuous wet bead. Its
    // concave surface reflects a broad band of the sky and a soft glint,
    // never isolated white patches.
    if dl < 0.001 {
        let w = smoothstep01(1.0 - dl / 0.001);
        let nm = (d * 0.5 + Vec3::Y * 0.8 + v * 0.3).normalize();
        let mut m = sky(nm) * Vec3::new(0.3, 0.19, 0.17) * w;
        for l in lights {
            m += l.colour * ggx(nm, v, l.dir, 0.2, 0.06) * w * 0.25;
        }
        c += m.min(Vec3::splat(1.0));
    }
    c
}

fn smoothstep01(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}
