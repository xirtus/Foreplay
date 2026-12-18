// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Headless CPU portrait of a Persona face: learned head shape, real eyes,
//! lashes, brows and procedural skin detail, lit by a soft key with shadows,
//! fill, rim and sky, with per-channel skin scattering. Needs no GPU.
//!
//! `cargo run --release -p foreplay-persona --example persona_face_portrait -- \
//!     OUT.ppm --pssp mhr_lod0_face.pssp [--face N] [--yaw DEG] [--size W H] \
//!     [--age Y] [--smile S] [--head i=v,...] [--close]`
//!
//! `--before LOD1.pssp` renders the same framing the way Persona drew faces
//! before this change (lod1 mesh, flat albedo, no eyes or detail).

use std::io::Write as _;

use bevy_math::{Mat3, Vec3};
use foreplay_persona::face_detail::{
    FaceLandmarks, RegionSample, SkinLook, detail_normal, iris_colour, sclera_colour, skin_albedo,
    skin_roughness,
};
use foreplay_persona::face_space::{
    EyeGlobe, FaceParams, FaceRig, HairStrand, face_preset, vertex_normals,
};
use foreplay_persona::{PersonaBodyPreset, PersonaShapeSpace, preset_coefficients};

const KEY: Vec3 = Vec3::new(-0.55, 0.55, 0.63);
const FILL: Vec3 = Vec3::new(0.75, 0.1, 0.65);
const RIM: Vec3 = Vec3::new(0.55, 0.45, -0.7);

#[derive(Clone, Copy)]
struct Camera {
    eye: Vec3,
    basis: Mat3,
    focal: f32,
}

impl Camera {
    fn look(eye: Vec3, target: Vec3, focal: f32) -> Self {
        let back = (eye - target).normalize();
        let right = Vec3::Y.cross(back).normalize();
        let up = back.cross(right);
        Self {
            eye,
            basis: Mat3::from_cols(right, up, back),
            focal,
        }
    }
    fn project(&self, p: Vec3, w: usize, h: usize) -> Option<(f32, f32, f32)> {
        let v = self.basis.transpose() * (p - self.eye);
        let z = -v.z;
        if z < 0.01 {
            return None;
        }
        let s = self.focal * h as f32;
        Some((
            w as f32 * 0.5 + v.x / z * s,
            h as f32 * 0.5 - v.y / z * s,
            z,
        ))
    }
}

/// Orthographic depth map along a direction (for shadows and AO).
struct DepthMap {
    basis: Mat3,
    origin: Vec3,
    scale: f32,
    n: usize,
    depth: Vec<f32>,
}

impl DepthMap {
    fn new(dir: Vec3, centre: Vec3, half: f32, n: usize) -> Self {
        let d = dir.normalize();
        let up = if d.y.abs() > 0.95 { Vec3::Z } else { Vec3::Y };
        let r = up.cross(d).normalize();
        let u = d.cross(r);
        Self {
            basis: Mat3::from_cols(r, u, d),
            origin: centre,
            scale: n as f32 / (2.0 * half),
            n,
            depth: vec![f32::MAX; n * n],
        }
    }
    fn to_map(&self, p: Vec3) -> (f32, f32, f32) {
        let v = self.basis.transpose() * (p - self.origin);
        // depth: distance towards the light is smaller.
        (
            v.x * self.scale + self.n as f32 * 0.5,
            -v.y * self.scale + self.n as f32 * 0.5,
            v.z,
        )
    }
    fn raster(&mut self, pos: &[Vec3], tris: &[[u32; 3]]) {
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
    /// Fraction lit with a PCF kernel of `r` texels.
    fn lit(&self, p: Vec3, r: i32, bias: f32) -> f32 {
        let (x, y, z) = self.to_map(p);
        let (xi, yi) = (x as i32, y as i32);
        let mut lit = 0.0;
        let mut tot = 0.0;
        for dy in -r..=r {
            for dx in -r..=r {
                let (sx, sy) = (xi + dx, yi + dy);
                if sx < 0 || sy < 0 || sx >= self.n as i32 || sy >= self.n as i32 {
                    lit += 1.0;
                    tot += 1.0;
                    continue;
                }
                let w = 1.0 / (1.0 + (dx * dx + dy * dy) as f32 / (r * r).max(1) as f32);
                if z - bias <= self.depth[sy as usize * self.n + sx as usize] {
                    lit += w;
                }
                tot += w;
            }
        }
        lit / tot
    }
}

#[derive(Clone, Copy, Default)]
struct Sample {
    depth: f32,
    kind: u8, // 0 bg, 1 skin, 2 eye L, 3 eye R
    tri: u32,
    b: [f32; 3],
}

struct Scene {
    pos: Vec<Vec3>,
    nrm: Vec<Vec3>,
    rest_cm: Vec<Vec3>,
    ao: Vec<f32>,
    skin: Vec<[u32; 3]>,
    regions: Option<foreplay_persona::face_space::FaceRegions>,
    eyes: Vec<EyeGlobe>,
    strands: Vec<(HairStrand, Vec3)>,
    params: FaceParams,
    before: bool,
}

fn region_at(s: &Scene, t: [u32; 3], b: [f32; 3]) -> RegionSample {
    let Some(r) = &s.regions else {
        return RegionSample::default();
    };
    let f =
        |v: &Vec<f32>| v[t[0] as usize] * b[0] + v[t[1] as usize] * b[1] + v[t[2] as usize] * b[2];
    RegionSample {
        lips: f(&r.lips),
        lids: f(&r.lids),
        nose: f(&r.nose),
        cheeks: f(&r.cheeks),
        forehead: f(&r.forehead),
        beard: f(&r.beard),
        ears: f(&r.ears),
        face: f(&r.face),
    }
}

fn ggx(n: Vec3, v: Vec3, l: Vec3, rough: f32, f0: f32) -> f32 {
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

fn sky(n: Vec3) -> Vec3 {
    let t = 0.5 + 0.5 * n.y;
    Vec3::new(0.16, 0.15, 0.15).lerp(Vec3::new(0.36, 0.38, 0.42), t)
}

fn shade_before(n: Vec3, p: Vec3, cam: &Camera) -> Vec3 {
    // The lineup shader Persona used before: flat albedo, no detail.
    let albedo = Vec3::new(0.78, 0.55, 0.45);
    let key = Vec3::new(-0.45, 0.65, 0.62).normalize();
    let fill = Vec3::new(0.7, 0.25, 0.55).normalize();
    let rim = Vec3::new(0.3, 0.4, -0.85).normalize();
    let v = (cam.eye - p).normalize();
    let nk = n.dot(key);
    let wrap = ((nk + 0.35) / 1.35).max(0.0);
    let sss = (wrap - nk.max(0.0)).max(0.0) * Vec3::new(0.55, 0.18, 0.10);
    let diffuse = albedo * wrap * 1.15 + sss;
    let fl = albedo * ((n.dot(fill) + 0.2) / 1.2).max(0.0) * 0.35;
    let skyc = albedo * (0.5 + 0.5 * n.y) * Vec3::new(0.22, 0.24, 0.28);
    let r = (n.dot(rim)).max(0.0) * (1.0 - n.dot(v).max(0.0)).powi(2) * 0.9;
    let h = (key + v).normalize();
    let spec = n.dot(h).max(0.0).powf(40.0) * 0.12;
    diffuse + fl + skyc + Vec3::splat(r * 0.55 + spec)
}

#[allow(clippy::too_many_arguments)]
fn shade_skin(
    s: &Scene,
    cam: &Camera,
    shadow: &DepthMap,
    t: [u32; 3],
    b: [f32; 3],
    look: &SkinLook,
    lm: &FaceLandmarks,
) -> Vec3 {
    let p = s.pos[t[0] as usize] * b[0] + s.pos[t[1] as usize] * b[1] + s.pos[t[2] as usize] * b[2];
    let mut n =
        (s.nrm[t[0] as usize] * b[0] + s.nrm[t[1] as usize] * b[1] + s.nrm[t[2] as usize] * b[2])
            .normalize_or(Vec3::Y);
    let v = (cam.eye - p).normalize();
    if n.dot(v) < -0.2 {
        n = -n;
    }
    if s.before {
        return shade_before(n, p, cam);
    }
    let rest = s.rest_cm[t[0] as usize] * b[0]
        + s.rest_cm[t[1] as usize] * b[1]
        + s.rest_cm[t[2] as usize] * b[2];
    let ao = s.ao[t[0] as usize] * b[0] + s.ao[t[1] as usize] * b[1] + s.ao[t[2] as usize] * b[2];
    let r = region_at(s, t, b);
    let w1 = n
        .cross(if n.y.abs() > 0.9 { Vec3::X } else { Vec3::Y })
        .normalize();
    let w2 = n.cross(w1);
    let nd = detail_normal(n, rest, w1, w2, &r, look, lm);
    let albedo = skin_albedo(rest, &r, look);
    let rough = skin_roughness(&r);
    let key = KEY.normalize();
    let fill = FILL.normalize();
    let rim = RIM.normalize();
    // Shadows: a narrow and a wide filter; red light scatters further under the skin.
    // Normal offset against shadow acne on grazing surfaces.
    let ps = p + n * (0.0012 + 0.0025 * (1.0 - n.dot(KEY.normalize()).abs()));
    let sn = shadow.lit(ps, 2, 0.0008);
    let sw = shadow.lit(ps, 6, 0.0012);
    let sh = Vec3::new(
        sn * 0.25 + sw * 0.75,
        sn * 0.65 + sw * 0.35,
        sn * 0.85 + sw * 0.15,
    );
    // Per-channel normals: red sees a smoother surface.
    let mix = Vec3::new(0.35, 0.75, 0.9);
    let wrap = Vec3::new(0.42, 0.2, 0.14);
    let mut diff = Vec3::ZERO;
    for c in 0..3 {
        let nc = n.lerp(nd, mix[c]).normalize_or(n);
        let k = ((nc.dot(key) + wrap[c]) / (1.0 + wrap[c])).max(0.0);
        let f = ((nc.dot(fill) + wrap[c]) / (1.0 + wrap[c])).max(0.0);
        diff[c] = k * sh[c] * 1.4 + f * 0.3;
    }
    // Scatter tint where light wraps past the terminator.
    let nk = n.dot(key);
    let term = (((nk + 0.3) / 1.3).max(0.0) - nk.max(0.0)).max(0.0) * sw;
    let diffuse =
        albedo * (diff + sky(n) * ao * 0.7) + albedo * Vec3::new(0.5, 0.12, 0.06) * term * 1.2;
    // Rim through thin parts (ears, nose wings) reads warm.
    let rimv = (nd.dot(rim)).max(0.0) * (1.0 - nd.dot(v).max(0.0)).powi(3) * 0.8;
    let trans =
        (-n.dot(key)).max(0.0) * (r.ears * 0.6 + r.nose * 0.1) * Vec3::new(0.7, 0.2, 0.1) * sw;
    // Two-lobe specular on the detail normal, darker in pore cavities.
    let f0 = 0.028;
    let spec =
        (ggx(nd, v, key, rough, f0) * 0.85 + ggx(nd, v, key, rough * 0.55, f0) * 0.15) * sn * 1.6
            + ggx(nd, v, fill, rough, f0) * 0.4
            + ggx(nd, v, rim, rough * 0.8, f0) * 1.2;
    let spec = spec * ao.powf(0.5);
    diffuse + trans + Vec3::splat(spec + rimv * 0.25) * Vec3::new(1.0, 0.97, 0.95)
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

fn shade_eye(s: &Scene, cam: &Camera, shadow: &DepthMap, eye: &EyeGlobe, p: Vec3) -> Vec3 {
    let v = (cam.eye - p).normalize();
    let q = p - eye.centre;
    let d = q.normalize_or(Vec3::Z);
    let g = eye.gaze;
    let cosa = d.dot(g).clamp(-1.0, 1.0);
    let ang = cosa.acos();
    let iris_ang = (eye.iris_radius / eye.radius).asin();
    let pupil_ang = (eye.pupil_radius / eye.radius).asin();
    // Frame around the gaze axis for the iris angle.
    let ax = Vec3::Y.cross(g).normalize_or(Vec3::X);
    let ay = g.cross(ax);
    let theta = d.dot(ay).atan2(d.dot(ax));
    let lateral = q - g * q.dot(g);
    let rho_m = lateral.length();
    // Cornea: radius 7.8 mm meeting the globe at the limbus.
    let rc = 0.0078 * (eye.radius / 0.0119);
    let key = KEY.normalize();
    let sn = shadow.lit(p, 1, 0.0008);
    let sw = shadow.lit(p, 3, 0.0012);
    // Lid shadow and corner occlusion.
    let du = poly_dist(p, &eye.upper_margin);
    let dl = poly_dist(p, &eye.lower_margin);
    let lid = (0.18 + 0.82 * ((du / 0.0032).clamp(0.0, 1.0)).powf(0.8))
        * (0.55 + 0.45 * (dl / 0.0012).clamp(0.0, 1.0));
    let (albedo, nspec) = if ang < iris_ang {
        let rho = ((ang - pupil_ang) / (iris_ang - pupil_ang)).clamp(0.0, 1.0);
        let c = if ang < pupil_ang {
            Vec3::splat(0.004)
        } else {
            iris_colour(rho, theta, s.params.iris, s.params.seed)
        };
        let hz = (rc * rc - rho_m * rho_m).max(0.0).sqrt();
        (c, (lateral + g * hz).normalize_or(d))
    } else {
        let local = eye.centre * 0.0 + q;
        (sclera_colour(local, ang, s.params.seed), d)
    };
    let lit = ((d.dot(key) + 0.25) / 1.25).max(0.0) * (sn * 0.6 + sw * 0.4);
    let diffuse = albedo * (lit * 1.5 * lid + sky(d) * 0.8 * lid);
    // Wet surface: very smooth specular; the tear meniscus along the lower lid.
    let spec = (ggx(nspec, v, key, 0.06, 0.025) * sn * 1.6
        + ggx(nspec, v, FILL.normalize(), 0.08, 0.025) * 0.5)
        * (0.35 + 0.65 * lid);
    let env = 0.02 * (0.5 + 0.5 * nspec.reflect_neg(v).y).powi(2);
    let meniscus = if dl < 0.0005 {
        (1.0 - dl / 0.0005) * 0.06
    } else {
        0.0
    };
    diffuse + Vec3::splat(spec.min(60.0) + env + meniscus)
}

trait Reflect {
    fn reflect_neg(self, v: Vec3) -> Vec3;
}
impl Reflect for Vec3 {
    fn reflect_neg(self, v: Vec3) -> Vec3 {
        self * (2.0 * self.dot(v)) - v
    }
}

fn raster_gbuf(
    g: &mut [Sample],
    w: usize,
    h: usize,
    cam: &Camera,
    pos: &[Vec3],
    tris: &[[u32; 3]],
    kind: u8,
) {
    let proj: Vec<Option<(f32, f32, f32)>> = pos.iter().map(|&p| cam.project(p, w, h)).collect();
    for (ti, t) in tris.iter().enumerate() {
        let (Some(a), Some(b), Some(c)) = (
            proj[t[0] as usize],
            proj[t[1] as usize],
            proj[t[2] as usize],
        ) else {
            continue;
        };
        let area = (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0);
        if area.abs() < 1e-9 {
            continue;
        }
        let minx = a.0.min(b.0).min(c.0).floor().max(0.0) as usize;
        let maxx = (a.0.max(b.0).max(c.0).ceil().max(0.0) as usize).min(w - 1);
        let miny = a.1.min(b.1).min(c.1).floor().max(0.0) as usize;
        let maxy = (a.1.max(b.1).max(c.1).ceil().max(0.0) as usize).min(h - 1);
        for y in miny..=maxy {
            for x in minx..=maxx {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let w0 = ((b.0 - px) * (c.1 - py) - (b.1 - py) * (c.0 - px)) / area;
                let w1 = ((c.0 - px) * (a.1 - py) - (c.1 - py) * (a.0 - px)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                // Perspective-correct barycentrics.
                let (iz0, iz1, iz2) = (w0 / a.2, w1 / b.2, w2 / c.2);
                let s = iz0 + iz1 + iz2;
                let z = 1.0 / s;
                let i = y * w + x;
                if z >= g[i].depth {
                    continue;
                }
                g[i] = Sample {
                    depth: z,
                    kind,
                    tri: ti as u32,
                    b: [iz0 / s, iz1 / s, iz2 / s],
                };
            }
        }
    }
}

fn ambient_occlusion(
    pos: &[Vec3],
    nrm: &[Vec3],
    tris: &[[u32; 3]],
    centre: Vec3,
    half: f32,
    active: &[bool],
) -> Vec<f32> {
    let dirs: Vec<Vec3> = (0..48)
        .map(|i| {
            // Fibonacci sphere.
            let k = i as f32 + 0.5;
            let phi = (1.0 - 2.0 * k / 48.0).acos();
            let th = std::f32::consts::PI * (1.0 + 5f32.sqrt()) * k;
            Vec3::new(phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin())
        })
        .collect();
    let mut vis = vec![0.0_f32; pos.len()];
    let mut wsum = vec![0.0_f32; pos.len()];
    let maps: Vec<DepthMap> = std::thread::scope(|sc| {
        let hs: Vec<_> = dirs
            .chunks(12)
            .map(|chunk| {
                sc.spawn(move || {
                    chunk
                        .iter()
                        .map(|&d| {
                            let mut m = DepthMap::new(-d, centre, half, 1024);
                            m.raster(pos, tris);
                            m
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter()
            .flat_map(|h| h.join().unwrap_or_default())
            .collect()
    });
    for (m, &d) in maps.iter().zip(&dirs) {
        for i in 0..pos.len() {
            if !active[i] {
                continue;
            }
            let c = nrm[i].dot(d);
            if c <= 0.0 {
                continue;
            }
            let lit = m.lit(pos[i] + nrm[i] * 0.0006, 1, 0.0015);
            vis[i] += c * lit;
            wsum[i] += c;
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

fn draw_strands(
    img: &mut [Vec3],
    g: &[Sample],
    w: usize,
    h: usize,
    cam: &Camera,
    shadow: &DepthMap,
    s: &Scene,
) {
    let key = KEY.normalize();
    let pxs = cam.focal * h as f32;
    for (strand, col) in &s.strands {
        let n = strand.points.len();
        for k in 0..n - 1 {
            let (pa, pb) = (strand.points[k], strand.points[k + 1]);
            let (Some(a), Some(b)) = (cam.project(pa, w, h), cam.project(pb, w, h)) else {
                continue;
            };
            let t0 = k as f32 / (n - 1) as f32;
            let t1 = (k + 1) as f32 / (n - 1) as f32;
            let wa = (strand.root_width + (strand.tip_width - strand.root_width) * t0) * pxs / a.2;
            let wb = (strand.root_width + (strand.tip_width - strand.root_width) * t1) * pxs / b.2;
            let tang = (pb - pa).normalize_or(Vec3::Y);
            // Kajiya-Kay style: diffuse by sin(T,L), a soft highlight.
            let tl = tang.dot(key);
            let diff = (1.0 - tl * tl).max(0.0).sqrt();
            let lit = shadow.lit(pa, 1, 0.0015);
            let v = (cam.eye - pa).normalize();
            let th = (tang.dot((key + v).normalize())).abs();
            let spec = (1.0 - th * th).max(0.0).sqrt().powf(60.0) * 0.25;
            let c = *col * (0.2 + diff * lit * 0.9) + Vec3::splat(spec * lit * 0.12);
            let minx = (a.0.min(b.0) - wa.max(wb) - 2.0).max(0.0) as usize;
            let maxx = ((a.0.max(b.0) + wa.max(wb) + 2.0) as usize).min(w - 1);
            let miny = (a.1.min(b.1) - wa.max(wb) - 2.0).max(0.0) as usize;
            let maxy = ((a.1.max(b.1) + wa.max(wb) + 2.0) as usize).min(h - 1);
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len2 = (dx * dx + dy * dy).max(1e-6);
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                    let t = (((px - a.0) * dx + (py - a.1) * dy) / len2).clamp(0.0, 1.0);
                    let (cx, cy) = (a.0 + dx * t, a.1 + dy * t);
                    let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
                    let half = (wa + (wb - wa) * t).max(0.05) * 0.5;
                    // Thin hairs: coverage = width when sub-pixel.
                    let cov = if half < 0.5 {
                        (2.0 * half) * (1.0 - (dist / 1.0).min(1.0))
                    } else {
                        (half + 0.5 - dist).clamp(0.0, 1.0)
                    };
                    if cov <= 0.0 {
                        continue;
                    }
                    let z = a.2 + (b.2 - a.2) * t;
                    let i = y * w + x;
                    if g[i].kind != 0 && z > g[i].depth + 0.0012 {
                        continue;
                    }
                    let alpha = (cov * 0.9).min(0.95);
                    img[i] = img[i] * (1.0 - alpha) + c * alpha;
                }
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args[1].clone();
    let mut space: Option<PersonaShapeSpace> = None;
    let mut before: Option<PersonaShapeSpace> = None;
    let mut face = 0usize;
    let mut yaw = 0.0_f32;
    let (mut w, mut h) = (900usize, 1100usize);
    let mut close = false;
    let mut macro_view = false;
    let mut over: Vec<(String, String)> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match a {
            "--pssp" => {
                space = Some(
                    PersonaShapeSpace::from_bytes(&std::fs::read(&v).expect("read pssp"))
                        .expect("pssp"),
                )
            }
            "--before" => {
                before = Some(
                    PersonaShapeSpace::from_bytes(&std::fs::read(&v).expect("read pssp"))
                        .expect("pssp"),
                )
            }
            "--face" => face = v.parse().unwrap_or(0),
            "--yaw" => yaw = v.parse().unwrap_or(0.0),
            "--size" => {
                w = v.parse().unwrap_or(900);
                h = args.get(i + 2).and_then(|x| x.parse().ok()).unwrap_or(1100);
                i += 1;
            }
            "--macro" => {
                macro_view = true;
                i += 1;
                continue;
            }
            "--close" => {
                close = true;
                i += 1;
                continue;
            }
            _ => over.push((a.trim_start_matches("--").to_string(), v)),
        }
        i += 2;
    }
    let mut params = face_preset(face);
    for (k, v) in &over {
        match k.as_str() {
            "age" => params.age_years = v.parse().unwrap_or(params.age_years),
            "smile" => params.smile = v.parse().unwrap_or(params.smile),
            "lids" => params.lid_rest = v.parse().unwrap_or(params.lid_rest),
            "melanin" => params.melanin = v.parse().unwrap_or(params.melanin),
            "sex" => params.sex_spectrum = v.parse().unwrap_or(params.sex_spectrum),
            "head" => {
                for kv in v.split(',') {
                    if let Some((a, b)) = kv.split_once('=') {
                        if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<f32>()) {
                            if a < params.head.len() {
                                params.head[a] = b;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let preset = if params.sex_spectrum < 0.5 {
        PersonaBodyPreset::FemaleAthleticToned
    } else {
        PersonaBodyPreset::MaleAthleticMuscular
    };
    let body = preset_coefficients(preset);
    let height = preset.measurements().height_cm * 0.01;

    let sp = space.as_ref().expect("--pssp FILE (lod0, version 3)");
    let mut scene;
    let rig;
    if let Some(bsp) = &before {
        let pos = bsp.evaluate(&body, height);
        let skin: Vec<[u32; 3]> = bsp.faces.clone();
        let nrm = vertex_normals(&pos, &skin);
        scene = Scene {
            ao: vec![1.0; pos.len()],
            rest_cm: pos.clone(),
            pos,
            nrm,
            skin,
            regions: None,
            eyes: Vec::new(),
            strands: Vec::new(),
            params: params.clone(),
            before: true,
        };
        rig = None;
    } else {
        let r = FaceRig::new(sp, params.seed).expect("face rig");
        let pos = r.evaluate(sp, &body, &params, height);
        let nrm = vertex_normals(&pos, &r.skin_faces);
        scene = Scene {
            ao: vec![1.0; pos.len()],
            rest_cm: sp.mean.iter().map(|p| *p * 100.0).collect(),
            pos,
            nrm,
            skin: r.skin_faces.clone(),
            regions: Some(r.regions.clone()),
            eyes: Vec::new(),
            strands: Vec::new(),
            params: params.clone(),
            before: false,
        };
        rig = Some(r);
    }
    // Head frame: top of the head and the face front.
    let top = scene.pos.iter().map(|p| p.y).fold(f32::MIN, f32::max);
    let head_c = {
        let sel: Vec<Vec3> = scene
            .pos
            .iter()
            .copied()
            .filter(|p| p.y > top - 0.24)
            .collect();
        let c = sel.iter().copied().sum::<Vec3>() / sel.len() as f32;
        Vec3::new(c.x, top - 0.115, c.z)
    };
    // Yaw the body about the head centre (camera stays put).
    let rot = Mat3::from_rotation_y(yaw.to_radians());
    let turn = |p: Vec3| rot * (p - head_c) + head_c;
    for p in &mut scene.pos {
        *p = turn(*p);
    }
    for n in &mut scene.nrm {
        *n = rot * *n;
    }
    let cut = top - 0.55;
    let head_tris: Vec<[u32; 3]> = scene
        .skin
        .iter()
        .copied()
        .filter(|t| t.iter().any(|&v| scene.pos[v as usize].y > cut))
        .collect();
    let cam_d = 0.62;
    let front_z = scene
        .pos
        .iter()
        .filter(|p| p.y > top - 0.25)
        .map(|p| p.z)
        .fold(f32::MIN, f32::max);
    let (target, focal) = if macro_view {
        // Left eye, cheek and nose wing, about 7 cm across.
        (
            Vec3::new(head_c.x + 0.022, top - 0.135, front_z - 0.03),
            9.0,
        )
    } else if close {
        (head_c + Vec3::new(0.0, -0.022, 0.0), 2.9)
    } else {
        (head_c + Vec3::new(0.0, -0.035, 0.0), 1.75)
    };
    let cam = Camera::look(target + Vec3::new(0.0, 0.01, cam_d), target, focal);
    let look_at = cam.eye;

    if let Some(r) = &rig {
        let eyes = r.eyes(&scene.pos, look_at);
        let mut strands: Vec<(HairStrand, Vec3)> = Vec::new();
        let lash_col = Vec3::new(0.012, 0.009, 0.007);
        for l in r.lashes(&scene.pos, &scene.nrm, &eyes, params.seed) {
            strands.push((l, lash_col));
        }
        for b in r.brows(&scene.pos, &scene.nrm, &params, &eyes) {
            strands.push((b, params.hair_colour));
        }
        scene.eyes = eyes.into_iter().collect();
        scene.strands = strands;
    }

    // Shadow map (skin + eyes) from the key light, and AO.
    let mut all_pos = scene.pos.clone();
    let mut all_tris = head_tris.clone();
    for e in &scene.eyes {
        let base = all_pos.len() as u32;
        all_pos.extend_from_slice(&e.positions);
        all_tris.extend(
            e.indices
                .chunks_exact(3)
                .map(|c| [c[0] + base, c[1] + base, c[2] + base]),
        );
    }
    let mut shadow = DepthMap::new(-KEY.normalize(), head_c - Vec3::Y * 0.1, 0.36, 3072);
    shadow.raster(&all_pos, &all_tris);
    if !scene.before {
        let active: Vec<bool> = scene.pos.iter().map(|p| p.y > cut).collect();
        let ao_all = ambient_occlusion(
            &all_pos,
            &{
                let mut n = scene.nrm.clone();
                n.resize(all_pos.len(), Vec3::Z);
                n
            },
            &all_tris,
            head_c - Vec3::Y * 0.12,
            0.36,
            &{
                let mut a = active.clone();
                a.resize(all_pos.len(), false);
                a
            },
        );
        scene.ao = ao_all[..scene.pos.len()].to_vec();
    }

    let ss = 2usize;
    let (gw, gh) = (w * ss, h * ss);
    let mut g = vec![
        Sample {
            depth: f32::INFINITY,
            ..Default::default()
        };
        gw * gh
    ];
    raster_gbuf(&mut g, gw, gh, &cam, &scene.pos, &head_tris, 1);
    for (k, e) in scene.eyes.iter().enumerate() {
        let tris: Vec<[u32; 3]> = e
            .indices
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        raster_gbuf(&mut g, gw, gh, &cam, &e.positions, &tris, 2 + k as u8);
    }
    let look = SkinLook {
        age_years: params.age_years,
        sex_spectrum: params.sex_spectrum,
        melanin: params.melanin,
        seed: params.seed,
    };
    let lm = FaceLandmarks::default();
    let mut img = vec![Vec3::ZERO; gw * gh];
    let rows_per = gh.div_ceil(4);
    std::thread::scope(|sc| {
        for (ci, chunk) in img.chunks_mut(rows_per * gw).enumerate() {
            let (scene, cam, shadow, g, look, lm, head_tris) =
                (&scene, &cam, &shadow, &g, &look, &lm, &head_tris);
            let eye_tris: Vec<Vec<[u32; 3]>> = scene
                .eyes
                .iter()
                .map(|e| {
                    e.indices
                        .chunks_exact(3)
                        .map(|c| [c[0], c[1], c[2]])
                        .collect()
                })
                .collect();
            sc.spawn(move || {
                for (j, px) in chunk.iter_mut().enumerate() {
                    let idx = ci * rows_per * gw + j;
                    let (x, y) = (idx % gw, idx / gw);
                    let sm = g[idx];
                    *px = match sm.kind {
                        0 => {
                            let t = y as f32 / gh as f32;
                            let r =
                                ((x as f32 / gw as f32 - 0.5).powi(2) + (t - 0.4).powi(2)).sqrt();
                            Vec3::new(0.11, 0.1, 0.1) * (1.0 - r * 0.9).max(0.25)
                                + Vec3::new(0.02, 0.02, 0.025)
                        }
                        1 => shade_skin(
                            scene,
                            cam,
                            shadow,
                            head_tris[sm.tri as usize],
                            sm.b,
                            look,
                            lm,
                        ),
                        k => {
                            let e = &scene.eyes[(k - 2) as usize];
                            let t = eye_tris[(k - 2) as usize][sm.tri as usize];
                            let p = e.positions[t[0] as usize] * sm.b[0]
                                + e.positions[t[1] as usize] * sm.b[1]
                                + e.positions[t[2] as usize] * sm.b[2];
                            shade_eye(scene, cam, shadow, e, p)
                        }
                    };
                }
            });
        }
    });
    if !scene.before {
        draw_strands(&mut img, &g, gw, gh, &cam, &shadow, &scene);
    }
    let mut fo = std::io::BufWriter::new(std::fs::File::create(&out).expect("create output"));
    write!(fo, "P6\n{w} {h}\n255\n").expect("write");
    let mut bytes = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let mut acc = Vec3::ZERO;
            for sy in 0..ss {
                for sx in 0..ss {
                    acc += img[(y * ss + sy) * gw + x * ss + sx];
                }
            }
            let c = acc / (ss * ss) as f32 * 0.8;
            // ACES fit (Narkowicz).
            let c = (c * (c * 2.51 + Vec3::splat(0.03)))
                / (c * (c * 2.43 + Vec3::splat(0.59)) + Vec3::splat(0.14));
            for ch in [c.x, c.y, c.z] {
                let v = ch.clamp(0.0, 1.0);
                let s = if v <= 0.003_130_8 {
                    v * 12.92
                } else {
                    1.055 * v.powf(1.0 / 2.4) - 0.055
                };
                bytes.push((s * 255.0 + 0.5) as u8);
            }
        }
    }
    fo.write_all(&bytes).expect("write");
    println!("wrote {out}");
}
