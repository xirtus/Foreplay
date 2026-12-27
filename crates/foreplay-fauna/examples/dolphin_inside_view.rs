// SPDX-License-Identifier: MPL-2.0
//! Inside-view software renderer for cetaceans with live `foreplay-nature` digestion telemetry.
//!
//! Renders:
//! 1. `dolphin-inside-4panel.png` (1600×900 = four 800×450 panels)
//!    Bottlenose dolphin (`dolphin::BOTTLENOSE`) ingesting a 2.0 kg `salmon::grow()` fish,
//!    driven by `GutState::new(GutSpec::bottlenose_dolphin())` across:
//!    - Panel 1: t =   0 min — Swallow (fish entering beak → gullet, HIF 1.00×)
//!    - Panel 2: t =  15 min — Forestomach (fish inside forestomach, HIF 1.09×)
//!    - Panel 3: t =  60 min — HIF Peak (1.36× measured, warmth spreading outward)
//!    - Panel 4: t = 180 min — Return (HIF 1.00×, meal moving into main/pyloric/intestine)
//! 2. `blue-whale-inside.png` (1000×520)
//!    Blue whale (`whale::BLUE`) glass-skin anatomy driven by `GutState::new(GutSpec::blue_whale())`
//!    explicitly labeled as `2× scaled Guess`.
//!
//! Usage:
//!   cargo run --release --offline -p foreplay-fauna --example dolphin_inside_view -- <out_dir>

use bevy_math::{Quat, Vec3, vec3};
use foreplay_fauna::{Body, Innards, Organ, Pose, Tissue, dolphin, salmon, whale};
use foreplay_nature::gut::{GutSpec, GutState};
use image::{Rgb, RgbImage};
use std::path::PathBuf;

/// Tissue linear RGB color map (mirrors `foreplay-fauna/src/organs.rs::Tissue::colour`,
/// which is `pub(crate)`), slightly lifted for clarity inside deep-ocean translucent skin.
fn tissue_color(tissue: Tissue) -> Vec3 {
    match tissue {
        Tissue::Heart => vec3(0.72, 0.12, 0.14),
        Tissue::Lung => vec3(0.86, 0.44, 0.44),
        Tissue::Liver => vec3(0.46, 0.12, 0.08),
        Tissue::Gall => vec3(0.18, 0.44, 0.14),
        Tissue::Stomach => vec3(0.82, 0.48, 0.32),
        Tissue::Gut => vec3(0.84, 0.48, 0.36),
        Tissue::Colon => vec3(0.64, 0.38, 0.26),
        Tissue::Spleen => vec3(0.38, 0.09, 0.18),
        Tissue::Pancreas => vec3(0.82, 0.58, 0.34),
        Tissue::Kidney => vec3(0.48, 0.14, 0.12),
        Tissue::Bladder => vec3(0.76, 0.56, 0.36),
        Tissue::Airway => vec3(0.78, 0.78, 0.74),
        Tissue::Gullet => vec3(0.66, 0.28, 0.24),
        Tissue::Gland => vec3(0.54, 0.20, 0.16),
        Tissue::Brain => vec3(0.86, 0.66, 0.60),
        Tissue::Tongue => vec3(0.68, 0.26, 0.24),
        Tissue::Diaphragm => vec3(0.54, 0.18, 0.14),
        Tissue::Artery => vec3(0.80, 0.08, 0.08),
        Tissue::Vein => vec3(0.14, 0.22, 0.66),
        Tissue::Nerve => vec3(0.88, 0.76, 0.26),
        Tissue::Gill => vec3(0.68, 0.12, 0.14),
        Tissue::Oil => vec3(0.62, 0.44, 0.24),
        Tissue::Air => vec3(0.70, 0.80, 0.88),
    }
}

/// Camera using a mild perspective projection looking roughly from `-X` toward `+X`
/// so `+Z` (snout) sits on the right and `+Y` (back) points up.
#[derive(Clone, Copy)]
struct Camera {
    eye: Vec3,
    right: Vec3,
    up: Vec3,
    fwd: Vec3,
    focal_px: f32,
    width: usize,
    height: usize,
    y_offset_px: f32,
}

impl Camera {
    fn fit_bounds(
        min_b: Vec3,
        max_b: Vec3,
        width: usize,
        height: usize,
        azimuth_rad: f32,
        elevation_rad: f32,
        fill: f32,
        y_offset_px: f32,
        fov_y_deg: f32,
    ) -> Self {
        let target = 0.5 * (min_b + max_b);
        let dir = vec3(
            -azimuth_rad.cos() * elevation_rad.cos(),
            elevation_rad.sin(),
            azimuth_rad.sin() * elevation_rad.cos(),
        )
        .normalize();
        let fwd = -dir;
        let right = fwd.cross(Vec3::Y).normalize();
        let up = right.cross(fwd).normalize();

        let half = 0.5 * (max_b - min_b);
        let ext_r = half.x * right.x.abs() + half.y * right.y.abs() + half.z * right.z.abs();
        let ext_u = half.x * up.x.abs() + half.y * up.y.abs() + half.z * up.z.abs();
        let ext_d = half.x * fwd.x.abs() + half.y * fwd.y.abs() + half.z * fwd.z.abs();

        let tan_half_y = (fov_y_deg.to_radians() * 0.5).tan();
        let aspect = width as f32 / height as f32;
        let tan_half_x = tan_half_y * aspect;

        let dist_x = ext_r / (fill * tan_half_x) + ext_d * 0.85;
        let dist_y = ext_u / (fill * tan_half_y) + ext_d * 0.85;
        let dist = dist_x.max(dist_y);
        let eye = target + dir * dist;
        let focal_px = (height as f32 * 0.5) / tan_half_y;

        Self {
            eye,
            right,
            up,
            fwd,
            focal_px,
            width,
            height,
            y_offset_px,
        }
    }

    /// Projects a world point to `(sx, sy, depth)` where depth is positive along `fwd`.
    fn project(&self, p: Vec3) -> (f32, f32, f32) {
        let rel = p - self.eye;
        let depth = rel.dot(self.fwd).max(0.05);
        let inv = self.focal_px / depth;
        let sx = self.width as f32 * 0.5 + rel.dot(self.right) * inv;
        let sy = self.height as f32 * 0.5 - rel.dot(self.up) * inv + self.y_offset_px;
        (sx, sy, depth)
    }

    fn view_dir_from(&self, p: Vec3) -> Vec3 {
        (self.eye - p).normalize_or(Vec3::NEG_X)
    }
}

/// Closest-hit glass layer pixel so overlapping fins/seams never double-stack alpha.
#[derive(Clone, Copy)]
struct GlassPx {
    z: f32,
    rgb: Vec3,
    alpha: f32,
}

impl Default for GlassPx {
    fn default() -> Self {
        Self {
            z: f32::INFINITY,
            rgb: Vec3::ZERO,
            alpha: 0.0,
        }
    }
}

/// Software frame buffer with separate back-glass, opaque organ z-buffer, and front-glass layers.
struct Canvas {
    width: usize,
    height: usize,
    bg: Vec<Vec3>,
    back_glass: Vec<GlassPx>,
    opaque_z: Vec<f32>,
    opaque_rgb: Vec<Vec3>,
    front_glass: Vec<GlassPx>,
}

impl Canvas {
    fn new(width: usize, height: usize, warm_bg: f32) -> Self {
        let n = width * height;
        let mut bg = Vec::with_capacity(n);
        let top_col = vec3(0.022, 0.105, 0.185);
        let mid_col = vec3(0.012, 0.062, 0.128);
        let bot_col = vec3(0.004, 0.022, 0.056);
        let warm_tint = vec3(0.045, 0.020, 0.006);

        for y in 0..height {
            let v = y as f32 / (height - 1).max(1) as f32;
            let base = if v < 0.45 {
                top_col.lerp(mid_col, v / 0.45)
            } else {
                mid_col.lerp(bot_col, (v - 0.45) / 0.55)
            };
            // Subtle caustic shimmer near upper ocean band.
            let shaft_fade = (1.0 - v * 1.4).max(0.0).powi(2);
            for x in 0..width {
                let u = x as f32 / (width - 1).max(1) as f32;
                let ray = (u * 14.0 + v * 3.5).sin() * 0.5 + 0.5;
                let ray2 = (u * 23.0 - v * 2.1 + 1.2).sin() * 0.5 + 0.5;
                let caustic = shaft_fade * (ray * 0.6 + ray2 * 0.4) * 0.030;
                // Gentle radial vignette glow around center.
                let dx = (u - 0.5) * 1.6;
                let dy = (v - 0.48) * 1.9;
                let glow = (-(dx * dx + dy * dy)).exp();
                let mut c = base + vec3(0.015, 0.050, 0.080) * (glow * 0.55 + caustic);
                c += warm_tint * (glow * warm_bg);
                bg.push(c);
            }
        }

        Self {
            width,
            height,
            bg,
            back_glass: vec![GlassPx::default(); n],
            opaque_z: vec![f32::INFINITY; n],
            opaque_rgb: vec![Vec3::ZERO; n],
            front_glass: vec![GlassPx::default(); n],
        }
    }

    fn raster_opaque_tri_blend(
        &mut self,
        p0: (f32, f32, f32),
        p1: (f32, f32, f32),
        p2: (f32, f32, f32),
        c0: Vec3,
        c1: Vec3,
        c2: Vec3,
        alpha: f32,
        ignore_depth: bool,
    ) {
        let area = edge(p0.0, p0.1, p1.0, p1.1, p2.0, p2.1);
        if area.abs() < 1e-4 {
            return;
        }
        let inv_area = 1.0 / area;

        let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as isize;
        let max_x = p0
            .0
            .max(p1.0)
            .max(p2.0)
            .ceil()
            .min((self.width - 1) as f32) as isize;
        let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as isize;
        let max_y = p0
            .1
            .max(p1.1)
            .max(p2.1)
            .ceil()
            .min((self.height - 1) as f32) as isize;

        let w = self.width;
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = edge(p1.0, p1.1, p2.0, p2.1, px, py) * inv_area;
                let w1 = edge(p2.0, p2.1, p0.0, p0.1, px, py) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let z = w0 * p0.2 + w1 * p1.2 + w2 * p2.2;
                let idx = y as usize * w + x as usize;
                if ignore_depth || z < self.opaque_z[idx] {
                    let src = c0 * w0 + c1 * w1 + c2 * w2;
                    if alpha >= 0.99 {
                        self.opaque_z[idx] = z;
                        self.opaque_rgb[idx] = src;
                    } else if self.opaque_z[idx].is_finite() {
                        self.opaque_rgb[idx] = self.opaque_rgb[idx].lerp(src, alpha);
                    } else {
                        self.opaque_z[idx] = z;
                        self.opaque_rgb[idx] = src;
                    }
                }
            }
        }
    }

    fn raster_opaque_tri(
        &mut self,
        p0: (f32, f32, f32),
        p1: (f32, f32, f32),
        p2: (f32, f32, f32),
        c0: Vec3,
        c1: Vec3,
        c2: Vec3,
    ) {
        let area = edge(p0.0, p0.1, p1.0, p1.1, p2.0, p2.1);
        if area.abs() < 1e-4 {
            return;
        }
        let inv_area = 1.0 / area;

        let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as isize;
        let max_x = p0
            .0
            .max(p1.0)
            .max(p2.0)
            .ceil()
            .min((self.width - 1) as f32) as isize;
        let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as isize;
        let max_y = p0
            .1
            .max(p1.1)
            .max(p2.1)
            .ceil()
            .min((self.height - 1) as f32) as isize;

        let w = self.width;
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = edge(p1.0, p1.1, p2.0, p2.1, px, py) * inv_area;
                let w1 = edge(p2.0, p2.1, p0.0, p0.1, px, py) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let z = w0 * p0.2 + w1 * p1.2 + w2 * p2.2;
                let idx = y as usize * w + x as usize;
                if z < self.opaque_z[idx] {
                    self.opaque_z[idx] = z;
                    self.opaque_rgb[idx] = c0 * w0 + c1 * w1 + c2 * w2;
                }
            }
        }
    }

    fn raster_glass_tri(
        &mut self,
        is_front: bool,
        p0: (f32, f32, f32),
        p1: (f32, f32, f32),
        p2: (f32, f32, f32),
        c0: Vec3,
        c1: Vec3,
        c2: Vec3,
        a0: f32,
        a1: f32,
        a2: f32,
    ) {
        let area = edge(p0.0, p0.1, p1.0, p1.1, p2.0, p2.1);
        if area.abs() < 1e-4 {
            return;
        }
        let inv_area = 1.0 / area;

        let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as isize;
        let max_x = p0
            .0
            .max(p1.0)
            .max(p2.0)
            .ceil()
            .min((self.width - 1) as f32) as isize;
        let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as isize;
        let max_y = p0
            .1
            .max(p1.1)
            .max(p2.1)
            .ceil()
            .min((self.height - 1) as f32) as isize;

        let w = self.width;
        let target = if is_front {
            &mut self.front_glass
        } else {
            &mut self.back_glass
        };
        for y in min_y..=max_y {
            let py = y as f32 + 0.5;
            for x in min_x..=max_x {
                let px = x as f32 + 0.5;
                let w0 = edge(p1.0, p1.1, p2.0, p2.1, px, py) * inv_area;
                let w1 = edge(p2.0, p2.1, p0.0, p0.1, px, py) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                    continue;
                }
                let z = w0 * p0.2 + w1 * p1.2 + w2 * p2.2;
                let idx = y as usize * w + x as usize;
                let a = (a0 * w0 + a1 * w1 + a2 * w2).clamp(0.0, 1.0);
                let rgb = c0 * w0 + c1 * w1 + c2 * w2;
                if is_front {
                    if z < target[idx].z {
                        target[idx] = GlassPx { z, rgb, alpha: a };
                    }
                } else {
                    // For back glass, retain farthest silhouette backing (or strongest alpha).
                    if target[idx].alpha < a {
                        target[idx] = GlassPx { z, rgb, alpha: a };
                    }
                }
            }
        }
    }

    /// Adds a soft additive heat halo around a world point, visible through the glass skin.
    fn add_heat_halo(&mut self, cam: &Camera, center: Vec3, radius_m: f32, color: Vec3, strength: f32) {
        if strength <= 1e-4 {
            return;
        }
        let (cx, cy, depth) = cam.project(center);
        let rad_px = (radius_m * cam.focal_px / depth).max(8.0);
        let min_x = (cx - rad_px * 2.2).floor().max(0.0) as usize;
        let max_x = (cx + rad_px * 2.2).ceil().min((self.width - 1) as f32) as usize;
        let min_y = (cy - rad_px * 2.2).floor().max(0.0) as usize;
        let max_y = (cy + rad_px * 2.2).ceil().min((self.height - 1) as f32) as usize;
        let inv_r2 = 1.0 / (rad_px * rad_px);
        let w = self.width;
        for y in min_y..=max_y {
            let dy = y as f32 + 0.5 - cy;
            for x in min_x..=max_x {
                let dx = x as f32 + 0.5 - cx;
                let d2 = (dx * dx + dy * dy) * inv_r2;
                if d2 > 5.0 {
                    continue;
                }
                let fall = (-d2 * 0.95).exp() * strength;
                let idx = y * w + x;
                self.bg[idx] += color * (fall * 0.45);
                if self.opaque_z[idx].is_finite() {
                    self.opaque_rgb[idx] += color * (fall * 0.22);
                }
            }
        }
    }

    /// Composite: background → back glass → opaque organs → front glass (depth-checked).
    fn resolve(&self) -> Vec<Vec3> {
        let mut out = Vec::with_capacity(self.width * self.height);
        for i in 0..self.width * self.height {
            let mut col = self.bg[i];
            let bg_g = self.back_glass[i];
            if bg_g.alpha > 0.0 {
                col = col.lerp(bg_g.rgb, bg_g.alpha);
            }
            let oz = self.opaque_z[i];
            if oz.is_finite() {
                col = self.opaque_rgb[i];
            }
            let fg_g = self.front_glass[i];
            if fg_g.alpha > 0.0 && fg_g.z <= oz + 0.04 {
                col = col.lerp(fg_g.rgb, fg_g.alpha);
            }
            out.push(col);
        }
        out
    }
}

#[inline]
fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

fn srgb_u8(linear: f32) -> u8 {
    // Simple filmic highlight rolloff + sRGB transfer.
    let x = linear.max(0.0);
    let mapped = x / (1.0 + 0.35 * x);
    let s = if mapped <= 0.003_130_8 {
        mapped * 12.92
    } else {
        1.055 * mapped.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Computes posed centroid of an organ by name.
fn organ_centroid(organ: &Organ, body: &Body, posed: &[(Vec3, Vec3, Vec3)]) -> Vec3 {
    let mut sum = Vec3::ZERO;
    let mut count = 0usize;
    for &idx in &body.indices[organ.indices.clone()] {
        sum += posed[idx as usize].0;
        count += 1;
    }
    if count == 0 {
        Vec3::ZERO
    } else {
        sum / count as f32
    }
}

fn find_organ_centroid(innards: &Innards, posed: &[(Vec3, Vec3, Vec3)], name: &str) -> Vec3 {
    innards
        .organs
        .iter()
        .find(|o| o.name == name)
        .map(|o| organ_centroid(o, &innards.body, posed))
        .unwrap_or(Vec3::ZERO)
}

fn organ_bounds(body: &Body, posed: &[(Vec3, Vec3, Vec3)]) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for &(p, _, _) in posed {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let _ = body;
    (lo, hi)
}

/// Renders an opaque `Innards` mesh with chamber-specific glowing metabolic heat.
fn draw_innards(
    canvas: &mut Canvas,
    cam: &Camera,
    innards: &Innards,
    posed: &[(Vec3, Vec3, Vec3)],
    chamber_glow: [f32; 3],
    global_warmth: f32,
) {
    let key_dir = vec3(-0.62, 0.68, 0.39).normalize();
    let fill_dir = vec3(-0.45, -0.45, -0.77).normalize();
    let warm_amber = vec3(1.45, 0.56, 0.08);
    let warm_core = vec3(1.85, 0.92, 0.18);

    // Pre-project vertices for speed.
    let proj: Vec<(f32, f32, f32)> = posed.iter().map(|&(p, _, _)| cam.project(p)).collect();

    for organ in &innards.organs {
        let base_col = tissue_color(organ.tissue);
        let heat = match organ.name {
            "forestomach" => chamber_glow[0],
            "main stomach" | "pyloric stomach" => chamber_glow[1],
            "gut" => chamber_glow[2],
            _ => 0.0,
        };
        let organ_warm = (global_warmth * 0.28).clamp(0.0, 0.45);
        let is_active_stomach = heat > 0.01;
        let indices = &innards.body.indices[organ.indices.clone()];

        let shade = |idx: usize| -> Vec3 {
            let (pos, mut n, _) = posed[idx];
            let v = cam.view_dir_from(pos);
            // Flip normal if facing away so open/winding-inverted tubes still shade crisply.
            if n.dot(v) < 0.0 {
                n = -n;
            }
            let diff_k = n.dot(key_dir).max(0.0);
            let diff_f = n.dot(fill_dir).max(0.0) * 0.32;
            let rim = (1.0 - n.dot(v).abs()).powi(2) * 0.42;
            let h = (key_dir + v).normalize_or(v);
            let spec = n.dot(h).max(0.0).powf(24.0) * 0.26;
            let lit = base_col * (0.28 + 0.78 * diff_k + diff_f)
                + vec3(0.45, 0.65, 0.78) * (rim * 0.45)
                + Vec3::splat(spec);
            let mut col = lit.lerp(lit * vec3(1.22, 0.96, 0.76) + warm_amber * 0.14, organ_warm);
            if is_active_stomach {
                let glow_col = warm_amber.lerp(warm_core, (heat * 0.85).clamp(0.0, 1.0));
                let em_strength = 0.25 + 0.95 * heat;
                let core_rim = 0.55 + 0.45 * n.dot(v).abs();
                col = col.lerp(glow_col, (heat * 0.62).clamp(0.0, 0.85))
                    + glow_col * (em_strength * core_rim * 0.45);
            }
            col
        };

        for tri in indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            canvas.raster_opaque_tri(
                proj[i0],
                proj[i1],
                proj[i2],
                shade(i0),
                shade(i1),
                shade(i2),
            );
        }
    }
}

/// Renders the swallowed `salmon::grow()` fish transformed to `target_pos` with `rot` and `scale`.
/// When `xray_alpha < 1.0`, renders a clean internal reveal through the glowing stomach wall.
fn draw_swallowed_salmon(
    canvas: &mut Canvas,
    cam: &Camera,
    fish_body: &Body,
    fish_posed: &[(Vec3, Vec3, Vec3)],
    center_offset: Vec3,
    target_pos: Vec3,
    rot: Quat,
    scale: f32,
    heat_tint: f32,
    fade: f32,
    xray_alpha: f32,
) {
    if scale <= 0.01 || fade <= 0.01 || xray_alpha <= 0.01 {
        return;
    }
    let key_dir = vec3(-0.62, 0.68, 0.39).normalize();
    let warm_amber = vec3(1.5, 0.72, 0.18);

    let xform: Vec<(Vec3, Vec3, (f32, f32, f32))> = fish_posed
        .iter()
        .map(|&(p, n, _)| {
            let wp = target_pos + rot * ((p - center_offset) * scale);
            let wn = (rot * n).normalize_or(Vec3::Y);
            (wp, wn, cam.project(wp))
        })
        .collect();

    let shade = |idx: usize| -> Vec3 {
        let (wp, mut n, _) = xform[idx];
        let v = cam.view_dir_from(wp);
        if n.dot(v) < 0.0 {
            n = -n;
        }
        let raw = fish_body.vertices[idx].colour;
        // Gently brighten sockeye crimson/olive so it reads clearly as a swallowed fish inside glass.
        let base = (raw * 2.25 + vec3(0.10, 0.025, 0.02)).min(vec3(1.0, 0.85, 0.75));
        let diff = n.dot(key_dir).max(0.0);
        let rim = (1.0 - n.dot(v).abs()).powi(2) * 0.55;
        let h = (key_dir + v).normalize_or(v);
        let spec = n.dot(h).max(0.0).powf(20.0) * 0.35;
        let lit = base * (0.36 + 0.88 * diff) + vec3(0.95, 0.75, 0.55) * rim + Vec3::splat(spec);
        lit.lerp(warm_amber * 1.15, (heat_tint * 0.50).clamp(0.0, 0.70)) * fade.clamp(0.45, 1.0)
    };

    // For x-ray internal reveal inside the glowing stomach, draw triangles via painter's blend
    // using a lightweight local depth buffer so the fish silhouette itself stays self-occluded.
    if xray_alpha < 0.99 {
        let n_px = canvas.width * canvas.height;
        let mut fish_z = vec![f32::INFINITY; n_px];
        let mut fish_col = vec![Vec3::ZERO; n_px];
        let w = canvas.width;
        let h = canvas.height;
        for tri in fish_body.indices.chunks_exact(3) {
            let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
            let (p0, p1, p2) = (xform[i0].2, xform[i1].2, xform[i2].2);
            let area = edge(p0.0, p0.1, p1.0, p1.1, p2.0, p2.1);
            if area.abs() < 1e-4 {
                continue;
            }
            let inv_area = 1.0 / area;
            let (c0, c1, c2) = (shade(i0), shade(i1), shade(i2));
            let min_x = p0.0.min(p1.0).min(p2.0).floor().max(0.0) as isize;
            let max_x = p0.0.max(p1.0).max(p2.0).ceil().min((w - 1) as f32) as isize;
            let min_y = p0.1.min(p1.1).min(p2.1).floor().max(0.0) as isize;
            let max_y = p0.1.max(p1.1).max(p2.1).ceil().min((h - 1) as f32) as isize;
            for y in min_y..=max_y {
                let py = y as f32 + 0.5;
                for x in min_x..=max_x {
                    let px = x as f32 + 0.5;
                    let w0 = edge(p1.0, p1.1, p2.0, p2.1, px, py) * inv_area;
                    let w1 = edge(p2.0, p2.1, p0.0, p0.1, px, py) * inv_area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                        continue;
                    }
                    let z = w0 * p0.2 + w1 * p1.2 + w2 * p2.2;
                    let idx = y as usize * w + x as usize;
                    if z < fish_z[idx] {
                        fish_z[idx] = z;
                        fish_col[idx] = c0 * w0 + c1 * w1 + c2 * w2;
                    }
                }
            }
        }
        for i in 0..n_px {
            if fish_z[i].is_finite() {
                if canvas.opaque_z[i].is_finite() {
                    canvas.opaque_rgb[i] = canvas.opaque_rgb[i].lerp(fish_col[i], xray_alpha);
                } else {
                    canvas.opaque_z[i] = fish_z[i];
                    canvas.opaque_rgb[i] = fish_col[i];
                }
            }
        }
        return;
    }

    for tri in fish_body.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        canvas.raster_opaque_tri_blend(
            xform[i0].2,
            xform[i1].2,
            xform[i2].2,
            shade(i0),
            shade(i1),
            shade(i2),
            1.0,
            false,
        );
    }
}

/// Renders the outer `Body` as Fresnel translucent glass skin:
/// clear through the flank, crisp cyan-blue rim along silhouettes, optionally blushed warm near HIF peak.
fn draw_glass_skin(
    canvas: &mut Canvas,
    cam: &Camera,
    body: &Body,
    posed: &[(Vec3, Vec3, Vec3)],
    warm_center: Vec3,
    warm_radius: f32,
    warm_strength: f32,
) {
    let key_dir = vec3(-0.60, 0.72, 0.35).normalize();
    let cool_body = vec3(0.14, 0.42, 0.62);
    let cool_rim = vec3(0.32, 0.90, 1.15);
    let warm_blush = vec3(1.10, 0.46, 0.14);

    let proj: Vec<(f32, f32, f32)> = posed.iter().map(|&(p, _, _)| cam.project(p)).collect();
    let v_count = posed.len();
    let mut front_rgb = Vec::with_capacity(v_count);
    let mut front_a = Vec::with_capacity(v_count);
    let mut back_rgb = Vec::with_capacity(v_count);
    let mut back_a = Vec::with_capacity(v_count);
    let mut facing = Vec::with_capacity(v_count);

    for &(pos, n, _) in posed {
        let v = cam.view_dir_from(pos);
        let ndv = n.dot(v);
        facing.push(ndv);
        let abs_ndv = ndv.abs();
        let fresnel = (1.0 - abs_ndv).max(0.0).powf(2.6);
        let spec = n.dot((key_dir + v).normalize_or(v)).max(0.0).powf(32.0);
        let coat = n.dot(key_dir).max(0.0) * 0.25 + 0.15;

        // Warm blush spreading over the torso skin around the active digestive tract.
        let dist = pos.distance(warm_center) / warm_radius.max(0.1);
        let local_warm = (-(dist * dist) * 0.85).exp() * warm_strength;

        let f_col = (cool_body * coat).lerp(cool_rim, fresnel * 0.90)
            + Vec3::splat(spec * 0.55)
            + warm_blush * (local_warm * (0.28 + 0.48 * fresnel));
        let f_alpha = (0.045 + 0.72 * fresnel + 0.14 * spec + 0.09 * local_warm).clamp(0.0, 0.88);
        front_rgb.push(f_col);
        front_a.push(f_alpha);

        let b_col = vec3(0.06, 0.24, 0.40).lerp(vec3(0.18, 0.58, 0.78), fresnel * 0.75)
            + warm_blush * (local_warm * 0.18);
        let b_alpha = (0.08 + 0.24 * fresnel).clamp(0.0, 0.36);
        back_rgb.push(b_col);
        back_a.push(b_alpha);
    }

    for tri in body.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let avg_face = facing[i0] + facing[i1] + facing[i2];
        if avg_face >= 0.0 {
            canvas.raster_glass_tri(
                true,
                proj[i0],
                proj[i1],
                proj[i2],
                front_rgb[i0],
                front_rgb[i1],
                front_rgb[i2],
                front_a[i0],
                front_a[i1],
                front_a[i2],
            );
        } else {
            canvas.raster_glass_tri(
                false,
                proj[i0],
                proj[i1],
                proj[i2],
                back_rgb[i0],
                back_rgb[i1],
                back_rgb[i2],
                back_a[i0],
                back_a[i1],
                back_a[i2],
            );
        }
    }
}

/// Advances a `GutState` by `total_s` using fine 1-second fixed steps.
fn advance_gut(gut: &mut GutState, total_s: f32) {
    let steps = total_s.round().max(0.0) as u32;
    for _ in 0..steps {
        gut.step(1.0);
    }
    let rem = total_s - steps as f32;
    if rem > 1e-4 {
        gut.step(rem);
    }
}

fn print_gut_row(label: &str, hour: f32, gut: &GutState) {
    let c0 = gut.chamber_kg.first().copied().unwrap_or(0.0);
    let c1 = gut.chamber_kg.get(1).copied().unwrap_or(0.0);
    let c2 = gut.chamber_kg.get(2).copied().unwrap_or(0.0);
    let res = gut.residual_kg();
    println!(
        "{label:<22} hour={hour:>5.2}  hif={:.4}x  chamber_kg=[{c0:.4}, {c1:.4}, {c2:.4}]  absorbed_kg={:.4}  excr_ready_kg={:.4}  residual_kg={res:.2e}",
        gut.hif_multiplier, gut.absorbed_kg, gut.excretion_ready_kg,
    );
    assert!(
        res.abs() < 1e-4,
        "mass conservation residual too large for {label}: {res}"
    );
}

// ---------------------------------------------------------------------------
// Crisp 5×7 uppercase bitmap font + lightweight HUD drawing helpers
// ---------------------------------------------------------------------------

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00100, 0b01000],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        _ => [0; 7],
    }
}

fn blend_rect(img: &mut RgbImage, x0: u32, y0: u32, w: u32, h: u32, color: [u8; 3], alpha: f32) {
    let (iw, ih) = (img.width(), img.height());
    let x1 = (x0 + w).min(iw);
    let y1 = (y0 + h).min(ih);
    for y in y0.min(ih)..y1 {
        for x in x0.min(iw)..x1 {
            let p = img.get_pixel_mut(x, y);
            for c in 0..3 {
                p[c] = (p[c] as f32 * (1.0 - alpha) + color[c] as f32 * alpha + 0.5) as u8;
            }
        }
    }
}

fn draw_rect_border(img: &mut RgbImage, x0: u32, y0: u32, w: u32, h: u32, color: [u8; 3]) {
    if w == 0 || h == 0 {
        return;
    }
    let (iw, ih) = (img.width(), img.height());
    for x in x0..(x0 + w).min(iw) {
        if y0 < ih {
            img.put_pixel(x, y0, Rgb(color));
        }
        let yb = y0 + h - 1;
        if yb < ih {
            img.put_pixel(x, yb, Rgb(color));
        }
    }
    for y in y0..(y0 + h).min(ih) {
        if x0 < iw {
            img.put_pixel(x0, y, Rgb(color));
        }
        let xr = x0 + w - 1;
        if xr < iw {
            img.put_pixel(xr, y, Rgb(color));
        }
    }
}

fn draw_text(img: &mut RgbImage, x0: i32, y0: i32, text: &str, scale: i32, color: [u8; 3]) {
    let (iw, ih) = (img.width() as i32, img.height() as i32);
    let mut cx = x0;
    for ch in text.chars() {
        let rows = glyph_5x7(ch);
        for (ry, bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = cx + rx * scale + sx;
                            let py = y0 + ry as i32 * scale + sy;
                            if px >= 0 && px < iw && py >= 0 && py < ih {
                                img.put_pixel(px as u32, py as u32, Rgb(color));
                            }
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn text_width(text: &str, scale: i32) -> i32 {
    if text.is_empty() {
        0
    } else {
        (text.chars().count() as i32 * 6 - 1) * scale
    }
}

/// Draw a tiny horizontal progress bar with fill.
fn draw_bar(
    img: &mut RgbImage,
    x0: u32,
    y0: u32,
    w: u32,
    h: u32,
    frac: f32,
    fill: [u8; 3],
    track: [u8; 3],
) {
    blend_rect(img, x0, y0, w, h, track, 0.85);
    let fw = (w as f32 * frac.clamp(0.0, 1.0)).round() as u32;
    if fw > 0 {
        blend_rect(img, x0, y0, fw, h, fill, 1.0);
    }
}

fn canvas_to_rgb_image(canvas: &Canvas) -> RgbImage {
    let resolved = canvas.resolve();
    let mut img = RgbImage::new(canvas.width as u32, canvas.height as u32);
    for y in 0..canvas.height {
        for x in 0..canvas.width {
            let c = resolved[y * canvas.width + x];
            img.put_pixel(x as u32, y as u32, Rgb([srgb_u8(c.x), srgb_u8(c.y), srgb_u8(c.z)]));
        }
    }
    img
}

/// Subtle annotation dot + leader line inside the canvas.
fn draw_callout(
    img: &mut RgbImage,
    cam: &Camera,
    world_pt: Vec3,
    ox: u32,
    oy: u32,
    label: &str,
    label_offset: (i32, i32),
    color: [u8; 3],
) {
    let (sx, sy, _) = cam.project(world_pt);
    let px = ox as i32 + sx.round() as i32;
    let py = oy as i32 + sy.round() as i32;
    let lx = px + label_offset.0;
    let ly = py + label_offset.1;
    let (iw, ih) = (img.width() as i32, img.height() as i32);

    // Thin leader line.
    let steps = (px - lx).abs().max((py - ly).abs()).max(1);
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let x = (px as f32 + (lx - px) as f32 * t).round() as i32;
        let y = (py as f32 + (ly - py) as f32 * t).round() as i32;
        if x >= 0 && x < iw && y >= 0 && y < ih {
            let p = img.get_pixel_mut(x as u32, y as u32);
            for c in 0..3 {
                p[c] = (p[c] as f32 * 0.35 + color[c] as f32 * 0.65) as u8;
            }
        }
    }
    // Small glowing anchor dot.
    for dy in -2..=2 {
        for dx in -2..=2 {
            if dx * dx + dy * dy <= 5 {
                let x = px + dx;
                let y = py + dy;
                if x >= 0 && x < iw && y >= 0 && y < ih {
                    img.put_pixel(x as u32, y as u32, Rgb(color));
                }
            }
        }
    }
    let tw = text_width(label, 1) as u32;
    let bx = (lx - if label_offset.0 < 0 { tw as i32 + 4 } else { 0 }).max(ox as i32 + 4) as u32;
    let by = (ly - 5).max(oy as i32 + 38) as u32;
    blend_rect(img, bx, by, tw + 6, 11, [6, 16, 28], 0.72);
    draw_text(img, bx as i32 + 3, by as i32 + 2, label, 1, color);
}

fn blit_panel(dst: &mut RgbImage, src: &RgbImage, ox: u32, oy: u32) {
    for y in 0..src.height() {
        for x in 0..src.width() {
            dst.put_pixel(ox + x, oy + y, *src.get_pixel(x, y));
        }
    }
}

fn main() {
    let out_dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/amok-w7-shots/marine"));
    std::fs::create_dir_all(&out_dir).expect("create output directory");

    // -----------------------------------------------------------------------
    // 1. Bottlenose dolphin — 4-panel inside-view digestive time-lapse
    // -----------------------------------------------------------------------
    let d_body = dolphin::BOTTLENOSE.grow();
    let d_innards = dolphin::BOTTLENOSE.innards(0.03);
    let d_swimmer = dolphin::BOTTLENOSE.swimmer(Vec3::ZERO, 0.0, 0.32);
    let d_pose: Pose = d_swimmer.pose();
    let d_body_posed = d_body.posed(&d_pose);
    let d_innards_posed = d_innards.body.posed(&d_pose);
    let (d_min, d_max) = organ_bounds(&d_body, &d_body_posed);

    let forestomach_pt = find_organ_centroid(&d_innards, &d_innards_posed, "forestomach");
    let main_pt = find_organ_centroid(&d_innards, &d_innards_posed, "main stomach");
    let pyloric_pt = find_organ_centroid(&d_innards, &d_innards_posed, "pyloric stomach");
    let gut_pt = find_organ_centroid(&d_innards, &d_innards_posed, "gut");
    let brain_pt = find_organ_centroid(&d_innards, &d_innards_posed, "brain");
    let heart_pt = find_organ_centroid(&d_innards, &d_innards_posed, "heart");
    let liver_pt = find_organ_centroid(&d_innards, &d_innards_posed, "liver");

    // Exact anatomical mouth/beak-to-gullet entry point from dolphin::BOTTLENOSE.lips
    // (`x ≈ 0.08..0.11` plan length, `y ≈ -0.017` plan height, transformed by head bone 0).
    let (head_rot, head_start) = d_pose.joints[0];
    let mouth_local = vec3(
        0.0,
        -0.017,
        dolphin::JOINTS[0] - 0.082,
    ) * (dolphin::BOTTLENOSE.long * 0.001)
        - d_body.rest[0];
    let swallow_pos = head_start + head_rot * mouth_local;

    // Real sockeye salmon scaled down (~0.40×) to fit dolphin beak → gullet → forestomach.
    let s_body = salmon::grow();
    let s_pose = salmon::swimmer(Vec3::ZERO, 0.0, 0.18).pose();
    let s_posed = s_body.posed(&s_pose);
    let (s_min, s_max) = organ_bounds(&s_body, &s_posed);
    let s_center = 0.5 * (s_min + s_max);
    let salmon_scale = 0.40_f32;
    let salmon_rot = Quat::from_rotation_y(std::f32::consts::PI) * Quat::from_rotation_x(-0.14);

    // Real GutState::new(GutSpec::bottlenose_dolphin()) with a 2.0 kg meal.
    let meal_kg = 2.0_f32;
    let mut gut = GutState::new(GutSpec::bottlenose_dolphin());
    gut.ingest_kg(meal_kg);

    println!("=== Bottlenose Dolphin GutState (meal = {meal_kg:.2} kg, measured HIF/transit) ===");
    println!(
        "body_bounds=({d_min:.3}, {d_max:.3})  forestomach={forestomach_pt:.3}  salmon_len_scaled={:.3} m",
        (s_max.z - s_min.z) * salmon_scale
    );

    const PW: usize = 800;
    const PH: usize = 450;
    let mut sheet = RgbImage::new((PW * 2) as u32, (PH * 2) as u32);
    let d_cam = Camera::fit_bounds(
        d_min,
        d_max,
        PW,
        PH,
        0.10,   // subtle 3/4 side view so twin lungs & flippers read with depth
        0.04,
        0.88,
        6.0,
        24.0,
    );

    let stages: [(u32, u32, f32, &str, &str); 4] = [
        (0, 0, 0.0, "T=0 MIN  SWALLOW", "FISH ENTERING GULLET"),
        (PW as u32, 0, 900.0, "T=15 MIN  FORESTOMACH", "CHAMBER 0 DIGESTING"),
        (0, PH as u32, 3600.0, "T=60 MIN  HIF PEAK", "MEASURED +36% METABOLISM"),
        (PW as u32, PH as u32, 10800.0, "T=180 MIN  RETURN", "MEAL MOVING TO INTESTINE"),
    ];

    let mut elapsed_s = 0.0_f32;
    for (idx, (ox, oy, target_s, title, subtitle)) in stages.iter().enumerate() {
        let dt = (target_s - elapsed_s).max(0.0);
        if dt > 0.0 {
            advance_gut(&mut gut, dt);
            elapsed_s = *target_s;
        }
        print_gut_row(title, *target_s / 3600.0, &gut);

        let c0 = gut.chamber_kg[0];
        let c1 = gut.chamber_kg[1];
        let c2 = gut.chamber_kg[2];
        let hif = gut.hif_multiplier;
        let hif_norm = ((hif - 1.0) / 0.36).clamp(0.0, 1.0);

        let f0 = (c0 / meal_kg).clamp(0.0, 1.0);
        let f1 = (c1 / meal_kg).clamp(0.0, 1.0);
        let f2 = (c2 / meal_kg).clamp(0.0, 1.0);

        // Panel-specific glow boosts grounded in real chamber_kg & hif_multiplier.
        let chamber_glow = match idx {
            0 => [0.0, 0.0, 0.0],
            1 => [f0 * 0.92, f1 * 1.85, 0.0],
            2 => [f0 * 1.00, (f1 * 2.2 + 0.35 * hif_norm).clamp(0.0, 1.0), (f2 * 1.6).clamp(0.0, 0.6)],
            _ => [f0 * 0.42, (f1 * 1.55).clamp(0.0, 0.85), (f2 * 2.4).clamp(0.0, 1.0)],
        };

        let mut canvas = Canvas::new(PW, PH, hif_norm * 0.55);

        // Ambient metabolic heat halos anchored at real posed organ centroids.
        let amber = vec3(1.5, 0.58, 0.08);
        let peach = vec3(1.3, 0.48, 0.14);
        if chamber_glow[0] > 0.05 {
            canvas.add_heat_halo(&d_cam, forestomach_pt, 0.24, amber, chamber_glow[0] * 0.85);
        }
        if chamber_glow[1] > 0.05 {
            canvas.add_heat_halo(&d_cam, main_pt.lerp(pyloric_pt, 0.35), 0.22, amber, chamber_glow[1] * 0.80);
        }
        if chamber_glow[2] > 0.05 {
            canvas.add_heat_halo(&d_cam, gut_pt, 0.28, peach, chamber_glow[2] * 0.72);
        }
        if hif_norm > 0.2 {
            // Broad torso warmth halo at HIF peak.
            canvas.add_heat_halo(&d_cam, main_pt, 0.58, vec3(1.2, 0.44, 0.08), hif_norm * 0.42);
        }

        draw_innards(&mut canvas, &d_cam, &d_innards, &d_innards_posed, chamber_glow, hif_norm);

        // Place swallowed salmon naturally along beak -> forestomach -> chyme progression.
        match idx {
            0 => draw_swallowed_salmon(
                &mut canvas,
                &d_cam,
                &s_body,
                &s_posed,
                s_center,
                swallow_pos,
                salmon_rot,
                salmon_scale,
                0.0,
                1.0,
                1.0,
            ),
            1 => draw_swallowed_salmon(
                &mut canvas,
                &d_cam,
                &s_body,
                &s_posed,
                s_center,
                forestomach_pt + vec3(0.0, -0.005, 0.02),
                Quat::from_rotation_y(std::f32::consts::PI) * Quat::from_rotation_x(-0.08),
                salmon_scale * 0.85,
                0.28,
                1.0,
                0.78,
            ),
            2 => draw_swallowed_salmon(
                &mut canvas,
                &d_cam,
                &s_body,
                &s_posed,
                s_center,
                forestomach_pt + vec3(0.0, -0.01, 0.0),
                Quat::from_rotation_y(std::f32::consts::PI) * Quat::from_rotation_x(-0.18),
                salmon_scale * 0.64,
                0.68,
                0.92,
                0.55,
            ),
            _ => draw_swallowed_salmon(
                &mut canvas,
                &d_cam,
                &s_body,
                &s_posed,
                s_center,
                main_pt.lerp(pyloric_pt, 0.55),
                Quat::from_rotation_y(std::f32::consts::PI) * Quat::from_rotation_x(-0.22),
                salmon_scale * 0.40,
                0.85,
                0.78,
                0.42,
            ),
        }

        draw_glass_skin(
            &mut canvas,
            &d_cam,
            &d_body,
            &d_body_posed,
            forestomach_pt.lerp(main_pt, 0.5),
            0.78,
            hif_norm * 0.72,
        );

        let panel_img = canvas_to_rgb_image(&canvas);
        blit_panel(&mut sheet, &panel_img, *ox, *oy);

        // Header bar.
        blend_rect(&mut sheet, *ox, *oy, PW as u32, 36, [4, 12, 24], 0.80);
        draw_text(&mut sheet, *ox as i32 + 14, *oy as i32 + 8, title, 2, [226, 242, 255]);
        draw_text(&mut sheet, *ox as i32 + 14, *oy as i32 + 25, subtitle, 1, [132, 178, 212]);

        // HIF multiplier badge on top right.
        let hif_str = format!("HIF {:.2}X", hif);
        let badge_w = text_width(&hif_str, 2) as u32 + 20;
        let badge_x = ox + PW as u32 - badge_w - 12;
        let badge_bg = if hif_norm > 0.7 {
            [178, 72, 16]
        } else if hif_norm > 0.1 {
            [92, 62, 24]
        } else {
            [18, 52, 82]
        };
        blend_rect(&mut sheet, badge_x, oy + 6, badge_w, 24, badge_bg, 0.92);
        draw_rect_border(
            &mut sheet,
            badge_x,
            oy + 6,
            badge_w,
            24,
            if hif_norm > 0.7 { [255, 196, 88] } else { [82, 168, 218] },
        );
        draw_text(
            &mut sheet,
            badge_x as i32 + 10,
            *oy as i32 + 11,
            &hif_str,
            2,
            if hif_norm > 0.7 { [255, 244, 200] } else { [208, 238, 255] },
        );

        // Organ callouts on key panels for instant readability.
        if idx == 0 {
            draw_callout(&mut sheet, &d_cam, swallow_pos, *ox, *oy, "2.0 KG SALMON", (22, 42), [255, 178, 128]);
            draw_callout(&mut sheet, &d_cam, brain_pt, *ox, *oy, "BRAIN", (-36, -54), [232, 186, 174]);
            draw_callout(&mut sheet, &d_cam, heart_pt, *ox, *oy, "HEART", (-24, 52), [240, 118, 124]);
        } else if idx == 1 {
            draw_callout(&mut sheet, &d_cam, forestomach_pt, *ox, *oy, "FORESTOMACH", (-18, -58), [255, 196, 96]);
            draw_callout(&mut sheet, &d_cam, liver_pt, *ox, *oy, "LIVER", (18, 52), [216, 126, 108]);
        } else if idx == 2 {
            draw_callout(&mut sheet, &d_cam, forestomach_pt, *ox, *oy, "WARM PEAK", (-14, -58), [255, 224, 118]);
            draw_callout(&mut sheet, &d_cam, main_pt, *ox, *oy, "MAIN + PYLORIC", (-20, 56), [255, 172, 74]);
        } else {
            draw_callout(&mut sheet, &d_cam, gut_pt, *ox, *oy, "INTESTINE", (-18, 54), [255, 186, 132]);
        }

        // Bottom telemetry strip with chamber mass bars + absorbed total.
        let bar_y = oy + PH as u32 - 34;
        blend_rect(&mut sheet, *ox, bar_y, PW as u32, 34, [4, 12, 24], 0.84);

        let bar_specs = [
            ("FORE", c0, [255, 172, 62]),
            ("MAIN", c1, [242, 120, 56]),
            ("INT", c2, [218, 118, 96]),
        ];
        let mut bx = ox + 14;
        for (lbl, val, col) in bar_specs {
            let txt = format!("{lbl} {val:.2}KG");
            draw_text(&mut sheet, bx as i32, bar_y as i32 + 7, &txt, 1, [206, 228, 246]);
            draw_bar(&mut sheet, bx, bar_y + 19, 132, 7, val / meal_kg, col, [26, 42, 64]);
            bx += 154;
        }
        let abs_txt = format!("ABSORBED {:.2} KG  RES {:.1e}", gut.absorbed_kg, gut.residual_kg().abs());
        draw_text(&mut sheet, (ox + PW as u32 - 228) as i32, bar_y as i32 + 13, &abs_txt, 1, [142, 224, 192]);

        draw_rect_border(&mut sheet, *ox, *oy, PW as u32, PH as u32, [42, 92, 132]);
    }

    let dolphin_path = out_dir.join("dolphin-inside-4panel.png");
    sheet.save(&dolphin_path).expect("save dolphin-inside-4panel.png");

    // -----------------------------------------------------------------------
    // 2. Bonus hero PNG: Blue whale inside view (2× scaled Guess)
    // -----------------------------------------------------------------------
    let w_body = whale::BLUE.grow(false);
    let w_innards = whale::BLUE.innards(false, 0.25);
    let w_swimmer = whale::BLUE.swimmer(false, Vec3::ZERO, 0.0, 0.45);
    let w_pose: Pose = w_swimmer.pose();
    let w_body_posed = w_body.posed(&w_pose);
    let w_innards_posed = w_innards.body.posed(&w_pose);
    let (w_min, w_max) = organ_bounds(&w_body, &w_body_posed);

    let w_fore = find_organ_centroid(&w_innards, &w_innards_posed, "forestomach");
    let w_main = find_organ_centroid(&w_innards, &w_innards_posed, "main stomach");
    let w_gut = find_organ_centroid(&w_innards, &w_innards_posed, "gut");
    let w_heart = find_organ_centroid(&w_innards, &w_innards_posed, "heart");
    let w_brain = find_organ_centroid(&w_innards, &w_innards_posed, "brain");

    // Real GutState::new(GutSpec::blue_whale()) stepped to its 2× scaled HIF peak (t = 2 h = 7200 s).
    let whale_meal_kg = 200.0_f32;
    let mut w_gut_state = GutState::new(GutSpec::blue_whale());
    w_gut_state.ingest_kg(whale_meal_kg);
    advance_gut(&mut w_gut_state, 7_200.0);

    println!("\n=== Blue Whale GutState (meal = {whale_meal_kg:.1} kg, 2x scaled Guess from dolphin) ===");
    print_gut_row("BLUE WHALE PEAK (2H)", 2.0, &w_gut_state);
    let rep = w_gut_state.spec.provenance_report();
    println!(
        "provenance: measured={}  guesses={}  (every blue whale rate is 2x scaled Guess)",
        rep.measured.len(),
        rep.guesses.len()
    );

    const WW: usize = 1000;
    const WH: usize = 520;
    let w_cam = Camera::fit_bounds(
        w_min,
        w_max,
        WW,
        WH,
        0.09,
        0.03,
        0.90,
        4.0,
        22.0,
    );
    let mut w_canvas = Canvas::new(WW, WH, 0.25);

    let wf0 = (w_gut_state.chamber_kg[0] / whale_meal_kg).clamp(0.0, 1.0);
    let wf1 = (w_gut_state.chamber_kg[1] / whale_meal_kg).clamp(0.0, 1.0);
    let wf2 = (w_gut_state.chamber_kg[2] / whale_meal_kg).clamp(0.0, 1.0);
    let w_glow = [wf0 * 0.90, (wf1 * 2.0 + 0.22).clamp(0.0, 0.92), (wf2 * 1.8).clamp(0.0, 0.55)];

    let amber = vec3(1.45, 0.56, 0.08);
    w_canvas.add_heat_halo(&w_cam, w_fore, 1.9, amber, w_glow[0] * 0.72);
    w_canvas.add_heat_halo(&w_cam, w_main, 1.8, amber, w_glow[1] * 0.68);
    w_canvas.add_heat_halo(&w_cam, w_gut, 2.2, vec3(1.3, 0.48, 0.14), w_glow[2] * 0.45);

    draw_innards(&mut w_canvas, &w_cam, &w_innards, &w_innards_posed, w_glow, 0.55);
    draw_glass_skin(&mut w_canvas, &w_cam, &w_body, &w_body_posed, w_fore.lerp(w_main, 0.5), 5.6, 0.46);

    let mut w_img = canvas_to_rgb_image(&w_canvas);

    // Header strip.
    blend_rect(&mut w_img, 0, 0, WW as u32, 46, [4, 12, 24], 0.82);
    draw_text(&mut w_img, 18, 10, "BLUE WHALE (24 M)  INSIDE VIEW", 2, [226, 244, 255]);
    draw_text(
        &mut w_img,
        18,
        29,
        "THREE-CHAMBER STOMACH AT T=2H  |  2X SCALED GUESS FROM BOTTLENOSE DOLPHIN",
        1,
        [255, 206, 122],
    );

    let w_badge = format!("HIF {:.2}X  (GUESS)", w_gut_state.hif_multiplier);
    let wb_w = text_width(&w_badge, 2) as u32 + 22;
    let wb_x = WW as u32 - wb_w - 16;
    blend_rect(&mut w_img, wb_x, 9, wb_w, 28, [120, 66, 18], 0.90);
    draw_rect_border(&mut w_img, wb_x, 9, wb_w, 28, [255, 196, 92]);
    draw_text(&mut w_img, wb_x as i32 + 11, 16, &w_badge, 2, [255, 240, 198]);

    // Organ callouts.
    draw_callout(&mut w_img, &w_cam, w_brain, 0, 0, "BRAIN", (6, -54), [232, 186, 174]);
    draw_callout(&mut w_img, &w_cam, w_heart, 0, 0, "HEART", (-8, 62), [240, 118, 124]);
    draw_callout(&mut w_img, &w_cam, w_fore, 0, 0, "FORESTOMACH", (-18, -68), [255, 204, 108]);
    draw_callout(&mut w_img, &w_cam, w_main, 0, 0, "MAIN+PYLORIC", (-14, 62), [255, 170, 82]);
    draw_callout(&mut w_img, &w_cam, w_gut, 0, 0, "INTESTINE", (-24, 54), [242, 152, 120]);

    // Bottom organ legend + telemetry bar.
    let leg_y = WH as u32 - 42;
    blend_rect(&mut w_img, 0, leg_y, WW as u32, 42, [4, 12, 24], 0.85);
    let legend = [
        ("HEART", Tissue::Heart),
        ("LUNG", Tissue::Lung),
        ("LIVER", Tissue::Liver),
        ("STOMACH", Tissue::Stomach),
        ("SPLEEN", Tissue::Spleen),
        ("KIDNEY", Tissue::Kidney),
        ("BRAIN", Tissue::Brain),
        ("GUT", Tissue::Gut),
        ("AIRWAY", Tissue::Airway),
    ];
    let mut lx = 18u32;
    for (name, tissue) in legend {
        let c = tissue_color(tissue);
        let sw = [srgb_u8(c.x), srgb_u8(c.y), srgb_u8(c.z)];
        blend_rect(&mut w_img, lx, leg_y + 9, 11, 11, sw, 1.0);
        draw_text(&mut w_img, lx as i32 + 15, leg_y as i32 + 11, name, 1, [206, 228, 246]);
        lx += 16 + text_width(name, 1) as u32 + 14;
    }
    let w_stats = format!(
        "MEAL 200KG | FORE {:.1}KG  MAIN {:.1}KG  INT {:.1}KG  ABS {:.1}KG  RES {:.1e} | PROVENANCE: 2X SCALED GUESS ({}/{} GUESS)",
        w_gut_state.chamber_kg[0],
        w_gut_state.chamber_kg[1],
        w_gut_state.chamber_kg[2],
        w_gut_state.absorbed_kg,
        w_gut_state.residual_kg().abs(),
        rep.guesses.len(),
        rep.measured.len() + rep.guesses.len(),
    );
    draw_text(&mut w_img, 18, leg_y as i32 + 28, &w_stats, 1, [166, 212, 238]);
    draw_rect_border(&mut w_img, 0, 0, WW as u32, WH as u32, [42, 92, 132]);

    let whale_path = out_dir.join("blue-whale-inside.png");
    w_img.save(&whale_path).expect("save blue-whale-inside.png");

    println!("\nSaved:\n  {}\n  {}", dolphin_path.display(), whale_path.display());
}
