// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file, You can obtain
// one at https://mozilla.org/MPL/2.0/.

//! Symplectic structure-preserving integrators, headless software clay truth
//! rasterization, and paired beauty-vs-clay verification compositing.

use bevy_math::{Mat4, Vec3, Vec4};

/// Structure-preserving symplectic time-integration schemes for separable
/// Hamiltonian systems $H(q, p) = T(p) + V(q)$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymplecticMethod {
    /// 2nd-order time-reversible Velocity Verlet integrator.
    VelocityVerlet,
    /// 4th-order Yoshida composition of three Velocity Verlet sub-steps.
    Yoshida4,
}

/// Energy conservation telemetry emitted by Hamiltonian trajectory checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnergyDriftReport {
    pub initial_energy: f64,
    pub final_energy: f64,
    pub max_abs_drift: f64,
    pub max_rel_drift: f64,
    pub steps: usize,
}

#[inline]
fn yoshida4_weights() -> (f64, f64) {
    let cbrt2 = 2.0_f64.cbrt();
    let w1 = 1.0 / (2.0 - cbrt2);
    let w0 = -cbrt2 * w1;
    (w1, w0)
}

#[inline]
fn eval_accel_checked(
    q: &[f64],
    accel: &impl Fn(&[f64], &mut [f64]),
    scratch_a: &mut [f64],
) -> Result<(), String> {
    accel(q, scratch_a);
    if scratch_a.iter().any(|a| !a.is_finite()) {
        return Err("acceleration callback produced non-finite value".to_owned());
    }
    Ok(())
}

/// Advances generalized coordinates `q` and canonical momenta `p` by one step
/// `dt` using a zero-allocation steady-state symplectic integrator.
///
/// The `accel` callback receives `q` and writes instantaneous acceleration
/// $a(q) = F(q) / m$ into `scratch_a`.
pub fn step_symplectic(
    method: SymplecticMethod,
    q: &mut [f64],
    p: &mut [f64],
    dt: f64,
    mass: f64,
    accel: &impl Fn(&[f64], &mut [f64]),
    scratch_a: &mut [f64],
) -> Result<(), String> {
    if q.len() != p.len() || q.len() != scratch_a.len() {
        return Err(format!(
            "slice length mismatch: q={}, p={}, scratch_a={}",
            q.len(),
            p.len(),
            scratch_a.len()
        ));
    }
    if !dt.is_finite() {
        return Err("time step dt must be finite".to_owned());
    }
    if !mass.is_finite() || mass <= 0.0 {
        return Err("mass must be finite and strictly positive".to_owned());
    }
    if q.iter().any(|v| !v.is_finite()) || p.iter().any(|v| !v.is_finite()) {
        return Err("state vectors q and p must be finite".to_owned());
    }
    if q.is_empty() {
        return Ok(());
    }

    match method {
        SymplecticMethod::VelocityVerlet => {
            eval_accel_checked(q, accel, scratch_a)?;
            let half_dt_m = 0.5 * dt * mass;
            let inv_m_dt = dt / mass;
            for (pi, ai) in p.iter_mut().zip(scratch_a.iter()) {
                *pi += half_dt_m * *ai;
            }
            for (qi, pi) in q.iter_mut().zip(p.iter()) {
                *qi += inv_m_dt * *pi;
            }
            eval_accel_checked(q, accel, scratch_a)?;
            for (pi, ai) in p.iter_mut().zip(scratch_a.iter()) {
                *pi += half_dt_m * *ai;
            }
        }
        SymplecticMethod::Yoshida4 => {
            let (w1, w0) = yoshida4_weights();
            let c = [0.5 * w1, 0.5 * (w1 + w0), 0.5 * (w0 + w1), 0.5 * w1];
            let d = [w1, w0, w1];

            eval_accel_checked(q, accel, scratch_a)?;
            let km0 = c[0] * dt * mass;
            for (pi, ai) in p.iter_mut().zip(scratch_a.iter()) {
                *pi += km0 * *ai;
            }

            for stage in 0..3 {
                let dm = (d[stage] * dt) / mass;
                for (qi, pi) in q.iter_mut().zip(p.iter()) {
                    *qi += dm * *pi;
                }
                eval_accel_checked(q, accel, scratch_a)?;
                let km = c[stage + 1] * dt * mass;
                for (pi, ai) in p.iter_mut().zip(scratch_a.iter()) {
                    *pi += km * *ai;
                }
            }
        }
    }

    if q.iter().any(|v| !v.is_finite()) || p.iter().any(|v| !v.is_finite()) {
        return Err("symplectic step overflowed to non-finite state".to_owned());
    }
    Ok(())
}

#[inline]
fn harmonic_energy(k: f64, mass: f64, q: f64, p: f64) -> f64 {
    0.5 * (p * p) / mass + 0.5 * k * (q * q)
}

fn validate_harmonic_params(
    k: f64,
    mass: f64,
    q0: f64,
    p0: f64,
    dt: f64,
) -> Result<(), String> {
    if !k.is_finite() || k < 0.0 {
        return Err("spring stiffness k must be finite and non-negative".to_owned());
    }
    if !mass.is_finite() || mass <= 0.0 {
        return Err("mass must be finite and strictly positive".to_owned());
    }
    if !q0.is_finite() || !p0.is_finite() {
        return Err("initial state (q0, p0) must be finite".to_owned());
    }
    if !dt.is_finite() {
        return Err("time step dt must be finite".to_owned());
    }
    Ok(())
}

/// Simulates a 1D harmonic oscillator $H = \frac{p^2}{2m} + \frac{1}{2} k q^2$
/// for `steps` steps and reports worst-case absolute and relative energy drift.
pub fn simulate_harmonic_oscillator(
    method: SymplecticMethod,
    k: f64,
    mass: f64,
    q0: f64,
    p0: f64,
    dt: f64,
    steps: usize,
) -> Result<EnergyDriftReport, String> {
    validate_harmonic_params(k, mass, q0, p0, dt)?;

    let initial_energy = harmonic_energy(k, mass, q0, p0);
    let mut q = [q0];
    let mut p = [p0];
    let mut scratch_a = [0.0_f64];
    let omega_sq = k / mass;
    let accel = |pos: &[f64], out: &mut [f64]| {
        out[0] = -omega_sq * pos[0];
    };

    let mut max_abs_drift = 0.0_f64;
    let mut final_energy = initial_energy;
    for _ in 0..steps {
        step_symplectic(method, &mut q, &mut p, dt, mass, &accel, &mut scratch_a)?;
        final_energy = harmonic_energy(k, mass, q[0], p[0]);
        let abs_drift = (final_energy - initial_energy).abs();
        if abs_drift > max_abs_drift {
            max_abs_drift = abs_drift;
        }
    }

    let max_rel_drift = if initial_energy.abs() > 1e-30 {
        max_abs_drift / initial_energy.abs()
    } else {
        0.0
    };

    Ok(EnergyDriftReport {
        initial_energy,
        final_energy,
        max_abs_drift,
        max_rel_drift,
        steps,
    })
}

/// Baseline non-symplectic explicit Euler integrator for a 1D harmonic
/// oscillator, used as an energy-drift comparison reference against symplectic
/// integrators.
pub fn simulate_harmonic_oscillator_explicit_euler(
    k: f64,
    mass: f64,
    q0: f64,
    p0: f64,
    dt: f64,
    steps: usize,
) -> Result<EnergyDriftReport, String> {
    validate_harmonic_params(k, mass, q0, p0, dt)?;

    let initial_energy = harmonic_energy(k, mass, q0, p0);
    let mut q = q0;
    let mut p = p0;
    let mut max_abs_drift = 0.0_f64;
    let mut final_energy = initial_energy;

    for _ in 0..steps {
        let q_next = q + dt * (p / mass);
        let p_next = p - dt * (k * q);
        if !q_next.is_finite() || !p_next.is_finite() {
            return Err("explicit Euler integration overflowed".to_owned());
        }
        q = q_next;
        p = p_next;
        final_energy = harmonic_energy(k, mass, q, p);
        let abs_drift = (final_energy - initial_energy).abs();
        if abs_drift > max_abs_drift {
            max_abs_drift = abs_drift;
        }
    }

    let max_rel_drift = if initial_energy.abs() > 1e-30 {
        max_abs_drift / initial_energy.abs()
    } else {
        0.0
    };

    Ok(EnergyDriftReport {
        initial_energy,
        final_energy,
        max_abs_drift,
        max_rel_drift,
        steps,
    })
}

/// Studio lighting and surface configuration for headless clay truth rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClayShadingConfig {
    /// Linear-space matte clay base albedo `[r, g, b]` in `[0.0, 1.0]`.
    pub base_rgb: [f32; 3],
    /// Background RGBA8 fill for missed pixels; `bg_rgba[3]` defaults to `0`.
    pub bg_rgba: [u8; 4],
    /// World-space directional key light vector (pointing toward the light).
    pub key_dir: Vec3,
    /// World-space directional fill light vector (pointing toward the light).
    pub fill_dir: Vec3,
    /// World-space directional rim light vector (pointing toward the light).
    pub rim_dir: Vec3,
    /// Enable counter-clockwise NDC front-face culling.
    pub cull_backfaces: bool,
}

impl Default for ClayShadingConfig {
    fn default() -> Self {
        Self {
            base_rgb: [0.56, 0.53, 0.50],
            bg_rgba: [24, 26, 30, 0],
            key_dir: Vec3::new(0.55, 0.72, 0.42).normalize(),
            fill_dir: Vec3::new(-0.65, 0.25, 0.71).normalize(),
            rim_dir: Vec3::new(-0.20, 0.55, -0.81).normalize(),
            cull_backfaces: true,
        }
    }
}

#[derive(Clone, Copy)]
struct ClipVertex {
    clip: Vec4,
    normal: Vec3,
}

fn clip_triangle_near_w(tri: [ClipVertex; 3], min_w: f32) -> ([ClipVertex; 4], usize) {
    let mut out = [tri[0]; 4];
    let mut count = 0usize;

    for i in 0..3 {
        let curr = tri[i];
        let next = tri[(i + 1) % 3];
        let curr_in = curr.clip.w >= min_w;
        let next_in = next.clip.w >= min_w;

        if curr_in {
            if count < 4 {
                out[count] = curr;
                count += 1;
            }
            if !next_in {
                let denom = curr.clip.w - next.clip.w;
                if denom.abs() > 1e-12 {
                    let t = ((curr.clip.w - min_w) / denom).clamp(0.0, 1.0);
                    if count < 4 {
                        out[count] = ClipVertex {
                            clip: curr.clip.lerp(next.clip, t),
                            normal: curr.normal.lerp(next.normal, t),
                        };
                        count += 1;
                    }
                }
            }
        } else if next_in {
            let denom = next.clip.w - curr.clip.w;
            if denom.abs() > 1e-12 {
                let t = ((next.clip.w - min_w) / denom).clamp(0.0, 1.0);
                if count < 4 {
                    out[count] = ClipVertex {
                        clip: next.clip.lerp(curr.clip, t),
                        normal: next.normal.lerp(curr.normal, t),
                    };
                    count += 1;
                }
            }
        }
    }

    (out, count)
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32) -> f32 {
    (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

#[inline]
fn linear_to_srgb_u8(c: f32) -> u8 {
    let x = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
    let s = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

#[inline]
fn unproject_view_dir(inv_vp: Option<Mat4>, ndc_x: f32, ndc_y: f32) -> Vec3 {
    let Some(inv) = inv_vp else {
        return Vec3::Z;
    };
    let near_h = inv * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
    let mid_h = inv * Vec4::new(ndc_x, ndc_y, 0.5, 1.0);
    if !near_h.is_finite()
        || !mid_h.is_finite()
        || near_h.w.abs() <= 1e-12
        || mid_h.w.abs() <= 1e-12
    {
        return Vec3::Z;
    }
    let p_near = near_h.truncate() / near_h.w;
    let p_mid = mid_h.truncate() / mid_h.w;
    let dir = (p_near - p_mid).normalize_or_zero();
    if dir.length_squared() > 0.0 && dir.is_finite() {
        dir
    } else {
        Vec3::Z
    }
}

#[inline]
fn shade_clay_pixel(
    normal: Vec3,
    view_dir: Vec3,
    base_linear: Vec3,
    key: Vec3,
    fill: Vec3,
    rim: Vec3,
) -> [u8; 3] {
    let key_diffuse = ((normal.dot(key) + 0.25) / 1.25).clamp(0.0, 1.0);
    let fill_diffuse = ((normal.dot(fill) + 0.35) / 1.35).clamp(0.0, 1.0);
    let hemi = (normal.y * 0.5 + 0.5).clamp(0.0, 1.0);

    let ndotv = normal.dot(view_dir).abs().clamp(0.0, 1.0);
    let rim_fresnel = (1.0 - ndotv).powf(2.5);
    let rim_lobe = (normal.dot(rim) * 0.5 + 0.5).clamp(0.0, 1.0);
    let rim_term = rim_fresnel * rim_lobe * 0.28;

    let irradiance = 0.78 * key_diffuse + 0.28 * fill_diffuse + 0.10 * hemi + 0.04;
    let linear_rgb = base_linear * irradiance + Vec3::splat(rim_term);

    [
        linear_to_srgb_u8(linear_rgb.x),
        linear_to_srgb_u8(linear_rgb.y),
        linear_to_srgb_u8(linear_rgb.z),
    ]
}

struct ClayShadingParams {
    cull_backfaces: bool,
    inv_vp: Option<Mat4>,
    base_linear: Vec3,
    key: Vec3,
    fill: Vec3,
    rim: Vec3,
}

struct ClayRenderTargets<'a> {
    width: usize,
    height: usize,
    zbuf: &'a mut [f32],
    rgba: &'a mut [u8],
    mask: &'a mut [u8],
}

fn rasterize_clay_subtriangle(
    v0: ClipVertex,
    v1: ClipVertex,
    v2: ClipVertex,
    params: &ClayShadingParams,
    targets: &mut ClayRenderTargets<'_>,
) {
    let width = targets.width;
    let height = targets.height;
    let inv_w0 = 1.0 / v0.clip.w;
    let inv_w1 = 1.0 / v1.clip.w;
    let inv_w2 = 1.0 / v2.clip.w;
    if !inv_w0.is_finite() || !inv_w1.is_finite() || !inv_w2.is_finite() {
        return;
    }

    let ndc0 = v0.clip.truncate() * inv_w0;
    let ndc1 = v1.clip.truncate() * inv_w1;
    let ndc2 = v2.clip.truncate() * inv_w2;
    if !ndc0.is_finite() || !ndc1.is_finite() || !ndc2.is_finite() {
        return;
    }

    let ndc_area = edge_fn(ndc0.x, ndc0.y, ndc1.x, ndc1.y, ndc2.x, ndc2.y);
    if !ndc_area.is_finite() || ndc_area.abs() <= 1e-12 {
        return;
    }
    if params.cull_backfaces && ndc_area <= 0.0 {
        return;
    }

    let w_f = width as f32;
    let h_f = height as f32;
    let sx0 = (ndc0.x * 0.5 + 0.5) * w_f;
    let sy0 = (0.5 - ndc0.y * 0.5) * h_f;
    let sx1 = (ndc1.x * 0.5 + 0.5) * w_f;
    let sy1 = (0.5 - ndc1.y * 0.5) * h_f;
    let sx2 = (ndc2.x * 0.5 + 0.5) * w_f;
    let sy2 = (0.5 - ndc2.y * 0.5) * h_f;

    let scr_area = edge_fn(sx0, sy0, sx1, sy1, sx2, sy2);
    if !scr_area.is_finite() || scr_area.abs() <= 1e-8 {
        return;
    }
    let inv_scr_area = 1.0 / scr_area;
    if !inv_scr_area.is_finite() {
        return;
    }

    let min_xf = sx0.min(sx1).min(sx2).floor();
    let max_xf = sx0.max(sx1).max(sx2).ceil();
    let min_yf = sy0.min(sy1).min(sy2).floor();
    let max_yf = sy0.max(sy1).max(sy2).ceil();

    if max_xf < 0.0 || max_yf < 0.0 || min_xf >= w_f || min_yf >= h_f {
        return;
    }

    let min_x = (min_xf.max(0.0) as usize).min(width - 1);
    let max_x = (max_xf.max(0.0) as usize).min(width - 1);
    let min_y = (min_yf.max(0.0) as usize).min(height - 1);
    let max_y = (max_yf.max(0.0) as usize).min(height - 1);

    for py in min_y..=max_y {
        let cy = py as f32 + 0.5;
        let ndc_y = 1.0 - (2.0 * cy) / h_f;
        let row_offset = py * width;
        for px in min_x..=max_x {
            let cx = px as f32 + 0.5;
            let b0 = edge_fn(sx1, sy1, sx2, sy2, cx, cy) * inv_scr_area;
            let b1 = edge_fn(sx2, sy2, sx0, sy0, cx, cy) * inv_scr_area;
            let b2 = edge_fn(sx0, sy0, sx1, sy1, cx, cy) * inv_scr_area;

            if !b0.is_finite()
                || !b1.is_finite()
                || !b2.is_finite()
                || b0 < -1e-6
                || b1 < -1e-6
                || b2 < -1e-6
            {
                continue;
            }

            let w0 = b0.max(0.0);
            let w1 = b1.max(0.0);
            let w2 = b2.max(0.0);
            let b_sum = w0 + w1 + w2;
            if b_sum <= 1e-12 || !b_sum.is_finite() {
                continue;
            }
            let inv_sum = 1.0 / b_sum;
            let nb0 = w0 * inv_sum;
            let nb1 = w1 * inv_sum;
            let nb2 = w2 * inv_sum;

            let ndc_z = nb0 * ndc0.z + nb1 * ndc1.z + nb2 * ndc2.z;
            if !ndc_z.is_finite() || !(0.0..=1.0).contains(&ndc_z) {
                continue;
            }

            let pix_idx = row_offset + px;
            if ndc_z >= targets.zbuf[pix_idx] {
                continue;
            }

            let w_inv = nb0 * inv_w0 + nb1 * inv_w1 + nb2 * inv_w2;
            if !w_inv.is_finite() || w_inv <= 1e-12 {
                continue;
            }
            let inv_w_interp = 1.0 / w_inv;
            let pw0 = (nb0 * inv_w0) * inv_w_interp;
            let pw1 = (nb1 * inv_w1) * inv_w_interp;
            let pw2 = (nb2 * inv_w2) * inv_w_interp;

            let n = (v0.normal * pw0 + v1.normal * pw1 + v2.normal * pw2).normalize_or_zero();
            if !n.is_finite() || n.length_squared() <= 1e-12 {
                continue;
            }

            let ndc_x = (2.0 * cx) / w_f - 1.0;
            let view_dir = unproject_view_dir(params.inv_vp, ndc_x, ndc_y);
            let rgb = shade_clay_pixel(
                n,
                view_dir,
                params.base_linear,
                params.key,
                params.fill,
                params.rim,
            );

            targets.zbuf[pix_idx] = ndc_z;
            targets.mask[pix_idx] = 255;
            let out_base = pix_idx * 4;
            targets.rgba[out_base] = rgb[0];
            targets.rgba[out_base + 1] = rgb[1];
            targets.rgba[out_base + 2] = rgb[2];
            targets.rgba[out_base + 3] = 255;
        }
    }
}

/// Renders a triangle mesh into an RGBA8 buffer and an explicit binary
/// foreground coverage mask (`255` on hit geometry, `0` on background).
///
/// Uses the zero-to-one (`[0.0, 1.0]`) NDC depth convention (matching
/// `bevy_math::Mat4::perspective_rh` and wgpu); fragments outside `[0.0, 1.0]`
/// are clipped.
///
/// The explicit mask ensures reliable silhouette extraction even when
/// `cfg.bg_rgba` uses an opaque alpha channel.
pub fn render_clay_mesh_with_mask(
    positions: &[Vec3],
    normals: &[Vec3],
    indices: &[u32],
    width: u32,
    height: u32,
    view_proj: Mat4,
    cfg: &ClayShadingConfig,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if width == 0 || height == 0 {
        return Err("render dimensions must be non-zero".to_owned());
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "render pixel count overflow".to_owned())?;
    let rgba_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| "RGBA buffer byte size overflow".to_owned())?;

    if positions.len() != normals.len() {
        return Err(format!(
            "positions/normals length mismatch: {} vs {}",
            positions.len(),
            normals.len()
        ));
    }
    if indices.len() % 3 != 0 {
        return Err(format!(
            "triangle index count must be a multiple of 3, got {}",
            indices.len()
        ));
    }
    if !view_proj.is_finite() {
        return Err("view_proj matrix must be finite".to_owned());
    }

    let vert_count = positions.len();
    for (i, &idx) in indices.iter().enumerate() {
        if (idx as usize) >= vert_count {
            return Err(format!(
                "index[{i}] = {idx} out of bounds for {vert_count} vertices"
            ));
        }
    }

    let mut rgba = Vec::with_capacity(rgba_len);
    for _ in 0..pixel_count {
        rgba.extend_from_slice(&cfg.bg_rgba);
    }
    let mut mask = vec![0_u8; pixel_count];
    let mut zbuf = vec![f32::INFINITY; pixel_count];

    let shading_params = ClayShadingParams {
        cull_backfaces: cfg.cull_backfaces,
        inv_vp: if view_proj.determinant().abs() > 1e-12 {
            Some(view_proj.inverse())
        } else {
            None
        },
        base_linear: Vec3::new(
            if cfg.base_rgb[0].is_finite() {
                cfg.base_rgb[0].max(0.0)
            } else {
                0.0
            },
            if cfg.base_rgb[1].is_finite() {
                cfg.base_rgb[1].max(0.0)
            } else {
                0.0
            },
            if cfg.base_rgb[2].is_finite() {
                cfg.base_rgb[2].max(0.0)
            } else {
                0.0
            },
        ),
        key: cfg.key_dir.normalize_or_zero(),
        fill: cfg.fill_dir.normalize_or_zero(),
        rim: cfg.rim_dir.normalize_or_zero(),
    };
    let mut targets = ClayRenderTargets {
        width: width as usize,
        height: height as usize,
        zbuf: &mut zbuf,
        rgba: &mut rgba,
        mask: &mut mask,
    };

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let p0 = positions[i0];
        let p1 = positions[i1];
        let p2 = positions[i2];
        let n0 = normals[i0];
        let n1 = normals[i1];
        let n2 = normals[i2];
        if !p0.is_finite()
            || !p1.is_finite()
            || !p2.is_finite()
            || !n0.is_finite()
            || !n1.is_finite()
            || !n2.is_finite()
        {
            continue;
        }

        let c0 = view_proj * Vec4::new(p0.x, p0.y, p0.z, 1.0);
        let c1 = view_proj * Vec4::new(p1.x, p1.y, p1.z, 1.0);
        let c2 = view_proj * Vec4::new(p2.x, p2.y, p2.z, 1.0);
        if !c0.is_finite() || !c1.is_finite() || !c2.is_finite() {
            continue;
        }

        let (clipped, count) = clip_triangle_near_w(
            [
                ClipVertex {
                    clip: c0,
                    normal: n0,
                },
                ClipVertex {
                    clip: c1,
                    normal: n1,
                },
                ClipVertex {
                    clip: c2,
                    normal: n2,
                },
            ],
            1e-5,
        );
        if count < 3 {
            continue;
        }

        for fan in 1..(count - 1) {
            rasterize_clay_subtriangle(
                clipped[0],
                clipped[fan],
                clipped[fan + 1],
                &shading_params,
                &mut targets,
            );
        }
    }

    Ok((rgba, mask))
}

/// Renders a triangle mesh into a studio clay RGBA8 buffer using a z-buffered
/// software rasterizer with matte wrap + rim shading and linear-to-sRGB output.
///
/// Uses the zero-to-one (`[0.0, 1.0]`) NDC depth convention (matching
/// `bevy_math::Mat4::perspective_rh` and wgpu); fragments outside `[0.0, 1.0]`
/// are clipped.
///
/// Hit geometry pixels are emitted with alpha `255`; missed background pixels
/// use `cfg.bg_rgba`.
pub fn render_clay_mesh_rgba(
    positions: &[Vec3],
    normals: &[Vec3],
    indices: &[u32],
    width: u32,
    height: u32,
    view_proj: Mat4,
    cfg: &ClayShadingConfig,
) -> Result<Vec<u8>, String> {
    let (rgba, _mask) =
        render_clay_mesh_with_mask(positions, normals, indices, width, height, view_proj, cfg)?;
    Ok(rgba)
}

/// Quantitative silhouette and luminance agreement metrics between a beauty
/// render and a clay truth render.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairCoverageMetrics {
    pub beauty_foreground_ratio: f32,
    pub clay_foreground_ratio: f32,
    pub silhouette_iou: f32,
    pub mean_beauty_luma: f32,
    pub mean_clay_luma: f32,
    pub silhouette_matches: bool,
}

#[inline]
fn read_pixel(rgba: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let base = (y * width + x) * 4;
    [rgba[base], rgba[base + 1], rgba[base + 2], rgba[base + 3]]
}

#[inline]
fn median4_u8(mut vals: [u8; 4]) -> u8 {
    vals.sort_unstable();
    ((vals[1] as u16 + vals[2] as u16) / 2) as u8
}

fn extract_foreground_mask(rgba: &[u8], width: usize, height: usize, bg_tolerance: u8) -> Vec<bool> {
    let c0 = read_pixel(rgba, width, 0, 0);
    let c1 = read_pixel(rgba, width, width - 1, 0);
    let c2 = read_pixel(rgba, width, 0, height - 1);
    let c3 = read_pixel(rgba, width, width - 1, height - 1);
    let corners = [c0, c1, c2, c3];
    let transparent_corners = corners.iter().filter(|c| c[3] == 0).count();

    let use_alpha_mask = if width > 1 && height > 1 {
        transparent_corners >= 3
    } else {
        transparent_corners == 4
    };

    let pixel_count = width * height;
    let mut mask = Vec::with_capacity(pixel_count);

    if use_alpha_mask {
        for px in rgba.chunks_exact(4) {
            mask.push(px[3] > 0);
        }
    } else {
        let bg = [
            median4_u8([c0[0], c1[0], c2[0], c3[0]]),
            median4_u8([c0[1], c1[1], c2[1], c3[1]]),
            median4_u8([c0[2], c1[2], c2[2], c3[2]]),
            median4_u8([c0[3], c1[3], c2[3], c3[3]]),
        ];
        for px in rgba.chunks_exact(4) {
            let fg = px[3] > 0
                && (px[0].abs_diff(bg[0]) > bg_tolerance
                    || px[1].abs_diff(bg[1]) > bg_tolerance
                    || px[2].abs_diff(bg[2]) > bg_tolerance
                    || px[3].abs_diff(bg[3]) > bg_tolerance);
            mask.push(fg);
        }
    }

    mask
}

#[inline]
fn bt709_luma_01(px: &[u8]) -> f64 {
    (0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64) / 255.0
}

/// Composites a `[beauty | divider | clay]` side-by-side RGBA8 verification
/// strip and computes silhouette IoU and luminance coverage metrics.
///
/// Returns `(composited_rgba, out_width, out_height, metrics)`.
pub fn compose_beauty_clay_pair(
    beauty_rgba: &[u8],
    clay_rgba: &[u8],
    width: u32,
    height: u32,
    divider_px: u32,
    bg_tolerance: u8,
) -> Result<(Vec<u8>, u32, u32, PairCoverageMetrics), String> {
    if width == 0 || height == 0 {
        return Err("image dimensions must be non-zero".to_owned());
    }
    let w = width as usize;
    let h = height as usize;
    let pixel_count = w
        .checked_mul(h)
        .ok_or_else(|| "image pixel count overflow".to_owned())?;
    let expected_len = pixel_count
        .checked_mul(4)
        .ok_or_else(|| "RGBA buffer length overflow".to_owned())?;

    if beauty_rgba.len() != expected_len {
        return Err(format!(
            "beauty_rgba length mismatch: got {}, expected {expected_len}",
            beauty_rgba.len()
        ));
    }
    if clay_rgba.len() != expected_len {
        return Err(format!(
            "clay_rgba length mismatch: got {}, expected {expected_len}",
            clay_rgba.len()
        ));
    }

    let out_width = width
        .checked_mul(2)
        .and_then(|dbl| dbl.checked_add(divider_px))
        .ok_or_else(|| "composited output width overflow".to_owned())?;
    let out_height = height;
    let out_len = (out_width as usize)
        .checked_mul(out_height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "composited RGBA buffer length overflow".to_owned())?;

    let beauty_fg = extract_foreground_mask(beauty_rgba, w, h, bg_tolerance);
    let clay_fg = extract_foreground_mask(clay_rgba, w, h, bg_tolerance);

    let mut beauty_fg_count = 0usize;
    let mut clay_fg_count = 0usize;
    let mut intersection = 0usize;
    let mut union = 0usize;
    let mut beauty_luma_sum = 0.0_f64;
    let mut clay_luma_sum = 0.0_f64;

    for i in 0..pixel_count {
        let bf = beauty_fg[i];
        let cf = clay_fg[i];
        if bf {
            beauty_fg_count += 1;
        }
        if cf {
            clay_fg_count += 1;
        }
        if bf && cf {
            intersection += 1;
        }
        if bf || cf {
            union += 1;
        }
        let base = i * 4;
        beauty_luma_sum += bt709_luma_01(&beauty_rgba[base..base + 4]);
        clay_luma_sum += bt709_luma_01(&clay_rgba[base..base + 4]);
    }

    let inv_pixels = 1.0 / (pixel_count as f32);
    let silhouette_iou = if union > 0 {
        (intersection as f32) / (union as f32)
    } else {
        0.0
    };

    let metrics = PairCoverageMetrics {
        beauty_foreground_ratio: beauty_fg_count as f32 * inv_pixels,
        clay_foreground_ratio: clay_fg_count as f32 * inv_pixels,
        silhouette_iou,
        mean_beauty_luma: (beauty_luma_sum / pixel_count as f64) as f32,
        mean_clay_luma: (clay_luma_sum / pixel_count as f64) as f32,
        silhouette_matches: silhouette_iou >= 0.90,
    };

    let divider_rgba: [u8; 4] = [48, 52, 58, 255];
    let row_bytes = w * 4;
    let div_w = divider_px as usize;
    let mut out = Vec::with_capacity(out_len);

    for y in 0..h {
        let row_start = y * row_bytes;
        out.extend_from_slice(&beauty_rgba[row_start..row_start + row_bytes]);
        for _ in 0..div_w {
            out.extend_from_slice(&divider_rgba);
        }
        out.extend_from_slice(&clay_rgba[row_start..row_start + row_bytes]);
    }

    Ok((out, out_width, out_height, metrics))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn test_look_at_rh(eye: Vec3, center: Vec3, up: Vec3) -> Mat4 {
        let f = (center - eye).normalize();
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        Mat4::from_cols(
            Vec4::new(s.x, u.x, -f.x, 0.0),
            Vec4::new(s.y, u.y, -f.y, 0.0),
            Vec4::new(s.z, u.z, -f.z, 0.0),
            Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        )
    }

    fn test_perspective_rh(fov_y_radians: f32, aspect_ratio: f32, z_near: f32, z_far: f32) -> Mat4 {
        let (sin_fov, cos_fov) = (0.5 * fov_y_radians).sin_cos();
        let h = cos_fov / sin_fov;
        let w = h / aspect_ratio;
        let r = z_far / (z_near - z_far);
        Mat4::from_cols(
            Vec4::new(w, 0.0, 0.0, 0.0),
            Vec4::new(0.0, h, 0.0, 0.0),
            Vec4::new(0.0, 0.0, r, -1.0),
            Vec4::new(0.0, 0.0, r * z_near, 0.0),
        )
    }

    fn build_subdivided_octahedron(
        center: Vec3,
        radius: f32,
        subdivisions: usize,
    ) -> (Vec<Vec3>, Vec<Vec3>, Vec<u32>) {
        let mut verts = vec![
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 0.0, -1.0),
        ];
        // Outward-facing CCW triangles.
        let mut tris: Vec<[u32; 3]> = vec![
            [0, 2, 4],
            [4, 2, 1],
            [1, 2, 5],
            [5, 2, 0],
            [4, 3, 0],
            [1, 3, 4],
            [5, 3, 1],
            [0, 3, 5],
        ];

        for _ in 0..subdivisions {
            let mut midpoint_cache: HashMap<(u32, u32), u32> = HashMap::new();
            let mut next_tris = Vec::with_capacity(tris.len() * 4);
            for [a, b, c] in tris {
                let ab = midpoint_index(a, b, &mut verts, &mut midpoint_cache);
                let bc = midpoint_index(b, c, &mut verts, &mut midpoint_cache);
                let ca = midpoint_index(c, a, &mut verts, &mut midpoint_cache);
                next_tris.push([a, ab, ca]);
                next_tris.push([b, bc, ab]);
                next_tris.push([c, ca, bc]);
                next_tris.push([ab, bc, ca]);
            }
            tris = next_tris;
        }

        let normals: Vec<Vec3> = verts.iter().map(|v| v.normalize()).collect();
        let positions: Vec<Vec3> = normals.iter().map(|n| center + *n * radius).collect();
        let mut indices = Vec::with_capacity(tris.len() * 3);
        for [a, b, c] in tris {
            indices.push(a);
            indices.push(b);
            indices.push(c);
        }
        (positions, normals, indices)
    }

    fn midpoint_index(
        i0: u32,
        i1: u32,
        verts: &mut Vec<Vec3>,
        cache: &mut HashMap<(u32, u32), u32>,
    ) -> u32 {
        let key = if i0 < i1 { (i0, i1) } else { (i1, i0) };
        if let Some(&idx) = cache.get(&key) {
            return idx;
        }
        let mid = (verts[i0 as usize] + verts[i1 as usize]).normalize();
        let idx = verts.len() as u32;
        verts.push(mid);
        cache.insert(key, idx);
        idx
    }

    #[test]
    fn yoshida4_beats_verlet_and_euler_on_harmonic_oscillator() {
        let steps = 10_000;
        let dt = 0.05;
        let k = 1.0;
        let mass = 1.0;
        let q0 = 1.0;
        let p0 = 0.0;

        let Ok(yoshida) =
            simulate_harmonic_oscillator(SymplecticMethod::Yoshida4, k, mass, q0, p0, dt, steps)
        else {
            panic!("yoshida4 simulation should succeed");
        };
        let Ok(verlet) = simulate_harmonic_oscillator(
            SymplecticMethod::VelocityVerlet,
            k,
            mass,
            q0,
            p0,
            dt,
            steps,
        ) else {
            panic!("velocity verlet simulation should succeed");
        };
        let Ok(euler) = simulate_harmonic_oscillator_explicit_euler(k, mass, q0, p0, dt, steps)
        else {
            panic!("explicit euler simulation should succeed");
        };

        assert_eq!(yoshida.steps, steps);
        assert!(
            yoshida.max_rel_drift < 1e-6,
            "Yoshida4 max_rel_drift {} exceeded 1e-6",
            yoshida.max_rel_drift
        );
        assert!(
            yoshida.max_rel_drift * 100.0 < verlet.max_rel_drift,
            "Yoshida4 ({}) should beat VelocityVerlet ({}) by >100x",
            yoshida.max_rel_drift,
            verlet.max_rel_drift
        );
        assert!(
            verlet.max_rel_drift * 1000.0 < euler.max_rel_drift,
            "Symplectic methods ({}) should beat explicit Euler ({}) by orders of magnitude",
            verlet.max_rel_drift,
            euler.max_rel_drift
        );
    }

    #[test]
    fn step_symplectic_validates_inputs_and_conserves_coupled_2dof_energy() {
        let mut q = [1.0, 0.0];
        let mut p = [0.0, 0.5];
        let mut bad_scratch = [0.0];
        let noop = |_q: &[f64], _a: &mut [f64]| {};

        assert!(step_symplectic(
            SymplecticMethod::Yoshida4,
            &mut q,
            &mut p,
            0.01,
            1.0,
            &noop,
            &mut bad_scratch
        )
        .is_err());

        let mut scratch = [0.0, 0.0];
        assert!(step_symplectic(
            SymplecticMethod::VelocityVerlet,
            &mut q,
            &mut p,
            f64::NAN,
            1.0,
            &noop,
            &mut scratch
        )
        .is_err());
        assert!(step_symplectic(
            SymplecticMethod::VelocityVerlet,
            &mut q,
            &mut p,
            0.01,
            0.0,
            &noop,
            &mut scratch
        )
        .is_err());

        // Coupled 2-DOF springs: V = 0.5*k1*q0^2 + 0.5*k2*q1^2 + 0.5*kc*(q0 - q1)^2.
        let (k1, k2, kc, mass) = (1.2_f64, 0.8_f64, 0.4_f64, 1.5_f64);
        let energy = |qv: &[f64], pv: &[f64]| {
            0.5 * (pv[0] * pv[0] + pv[1] * pv[1]) / mass
                + 0.5 * k1 * qv[0] * qv[0]
                + 0.5 * k2 * qv[1] * qv[1]
                + 0.5 * kc * (qv[0] - qv[1]).powi(2)
        };
        let e0 = energy(&q, &p);
        let accel = |qv: &[f64], av: &mut [f64]| {
            let f0 = -k1 * qv[0] - kc * (qv[0] - qv[1]);
            let f1 = -k2 * qv[1] + kc * (qv[0] - qv[1]);
            av[0] = f0 / mass;
            av[1] = f1 / mass;
        };

        for _ in 0..2_000 {
            let res = step_symplectic(
                SymplecticMethod::Yoshida4,
                &mut q,
                &mut p,
                0.025,
                mass,
                &accel,
                &mut scratch,
            );
            assert!(res.is_ok());
        }
        let rel_err = (energy(&q, &p) - e0).abs() / e0;
        assert!(rel_err < 1e-6, "2-DOF rel_err = {rel_err}");
    }

    #[test]
    fn clay_rasterizer_renders_lit_sphere_occlusion_and_rejects_bad_inputs() {
        let (mut positions, mut normals, mut indices) =
            build_subdivided_octahedron(Vec3::ZERO, 1.0, 2);
        let cfg = ClayShadingConfig::default();
        let view = test_look_at_rh(Vec3::new(0.0, 0.4, 3.2), Vec3::ZERO, Vec3::Y);
        let proj = test_perspective_rh(45.0_f32.to_radians(), 1.0, 0.1, 20.0);
        let vp = proj * view;

        // Error-path validation.
        assert!(render_clay_mesh_rgba(&positions, &normals, &indices, 0, 64, vp, &cfg).is_err());
        assert!(render_clay_mesh_rgba(&positions, &normals, &indices, 64, 0, vp, &cfg).is_err());
        assert!(
            render_clay_mesh_rgba(&positions, &normals[..1], &indices, 64, 64, vp, &cfg).is_err()
        );
        assert!(
            render_clay_mesh_rgba(&positions, &normals, &[0, 1], 64, 64, vp, &cfg).is_err()
        );
        let oob_idx = positions.len() as u32;
        assert!(
            render_clay_mesh_rgba(&positions, &normals, &[0, 1, oob_idx], 64, 64, vp, &cfg)
                .is_err()
        );

        let Ok((rgba, mask)) =
            render_clay_mesh_with_mask(&positions, &normals, &indices, 96, 96, vp, &cfg)
        else {
            panic!("clay rasterizer should succeed on valid sphere");
        };
        assert_eq!(rgba.len(), 96 * 96 * 4);
        assert_eq!(mask.len(), 96 * 96);

        let mut hit_count = 0usize;
        let mut min_luma = u8::MAX;
        let mut max_luma = 0_u8;
        for (i, &m) in mask.iter().enumerate() {
            let px = &rgba[i * 4..i * 4 + 4];
            if m == 255 {
                hit_count += 1;
                assert_eq!(px[3], 255);
                let luma = ((0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32)
                    .round()) as u8;
                min_luma = min_luma.min(luma);
                max_luma = max_luma.max(luma);
            } else {
                assert_eq!(m, 0);
                assert_eq!(px, &cfg.bg_rgba);
            }
        }
        assert!(hit_count > 500, "sphere should cover central viewport");
        assert!(
            max_luma > min_luma + 30,
            "lit clay shading should show form gradient: min={min_luma}, max={max_luma}"
        );

        // Depth occlusion test: place a flat front-facing quad with upward normal
        // in front of the sphere (drawn AFTER sphere) and a second back quad
        // behind the sphere; front quad must win, back quad must be occluded.
        let base_v = positions.len() as u32;
        // Front quad at z = 1.6 (closer to camera at z = 3.2), normal pointing -Y (dark).
        positions.extend_from_slice(&[
            Vec3::new(-0.35, -0.35, 1.6),
            Vec3::new(0.35, -0.35, 1.6),
            Vec3::new(0.35, 0.35, 1.6),
            Vec3::new(-0.35, 0.35, 1.6),
        ]);
        normals.extend_from_slice(&[Vec3::NEG_Y; 4]);
        indices.extend_from_slice(&[
            base_v,
            base_v + 1,
            base_v + 2,
            base_v,
            base_v + 2,
            base_v + 3,
        ]);

        // Back quad at z = -2.0 (behind sphere), normal pointing +Y (bright),
        // appended last so only z-buffer prevents it from overwriting.
        let back_v = positions.len() as u32;
        positions.extend_from_slice(&[
            Vec3::new(-0.8, -0.8, -2.0),
            Vec3::new(0.8, -0.8, -2.0),
            Vec3::new(0.8, 0.8, -2.0),
            Vec3::new(-0.8, 0.8, -2.0),
        ]);
        normals.extend_from_slice(&[Vec3::Y; 4]);
        indices.extend_from_slice(&[
            back_v,
            back_v + 1,
            back_v + 2,
            back_v,
            back_v + 2,
            back_v + 3,
        ]);

        let Ok(occ_rgba) = render_clay_mesh_rgba(&positions, &normals, &indices, 96, 96, vp, &cfg)
        else {
            panic!("occluded scene should render");
        };
        // Center pixel lies inside front quad (n = -Y), which is darker than sphere center (n ~ +Z/+Y).
        let center_idx = (48 * 96 + 48) * 4;
        assert_eq!(occ_rgba[center_idx + 3], 255);
        assert!(
            occ_rgba[center_idx] < rgba[center_idx],
            "front dark quad ({}) should occlude sphere ({}) and back bright quad",
            occ_rgba[center_idx],
            rgba[center_idx]
        );
    }

    #[test]
    fn beauty_clay_compositor_computes_exact_iou_and_dimensions() {
        let (positions, normals, indices) = build_subdivided_octahedron(Vec3::ZERO, 1.0, 2);
        let cfg = ClayShadingConfig::default();
        let view = test_look_at_rh(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
        let proj = test_perspective_rh(45.0_f32.to_radians(), 1.0, 0.1, 20.0);
        let vp = proj * view;

        let (w, h, div) = (64_u32, 64_u32, 4_u32);
        let Ok(clay) = render_clay_mesh_rgba(&positions, &normals, &indices, w, h, vp, &cfg)
        else {
            panic!("clay render should succeed");
        };

        // Construct a matching beauty render on an opaque dark background so both
        // corner-color foreground detection and alpha-0 clay detection are exercised.
        let mut beauty_opaque = vec![0_u8; (w * h * 4) as usize];
        for (i, px) in clay.chunks_exact(4).enumerate() {
            let base = i * 4;
            if px[3] > 0 {
                beauty_opaque[base] = px[0].saturating_add(30);
                beauty_opaque[base + 1] = px[1].saturating_sub(15).max(80);
                beauty_opaque[base + 2] = px[2].saturating_add(10);
                beauty_opaque[base + 3] = 255;
            } else {
                beauty_opaque[base] = 16;
                beauty_opaque[base + 1] = 18;
                beauty_opaque[base + 2] = 22;
                beauty_opaque[base + 3] = 255;
            }
        }

        let Ok((pair_rgba, out_w, out_h, metrics)) =
            compose_beauty_clay_pair(&beauty_opaque, &clay, w, h, div, 8)
        else {
            panic!("compositor should succeed on matching pair");
        };
        assert_eq!(out_w, w * 2 + div);
        assert_eq!(out_h, h);
        assert_eq!(pair_rgba.len(), (out_w * out_h * 4) as usize);
        assert!((metrics.silhouette_iou - 1.0).abs() < 1e-6);
        assert!(metrics.silhouette_matches);
        assert!(metrics.beauty_foreground_ratio > 0.1);
        assert!(metrics.mean_beauty_luma > 0.0);
        assert!(metrics.mean_clay_luma > 0.0);

        // Shift beauty horizontally by 16 pixels to verify mismatch detection.
        let mut shifted_beauty = vec![0_u8; (w * h * 4) as usize];
        let row_bytes = (w * 4) as usize;
        let shift_bytes = 16 * 4;
        for y in 0..h as usize {
            let row = y * row_bytes;
            for x in 0..w as usize {
                let dst = row + x * 4;
                if x >= 16 {
                    let src = row + x * 4 - shift_bytes;
                    shifted_beauty[dst..dst + 4].copy_from_slice(&beauty_opaque[src..src + 4]);
                } else {
                    shifted_beauty[dst..dst + 4].copy_from_slice(&[16, 18, 22, 255]);
                }
            }
        }

        let Ok((_pair2, _ow2, _oh2, shifted_metrics)) =
            compose_beauty_clay_pair(&shifted_beauty, &clay, w, h, div, 8)
        else {
            panic!("compositor should succeed on shifted pair");
        };
        assert!(
            shifted_metrics.silhouette_iou < 0.90,
            "shifted IoU {} should be < 0.90",
            shifted_metrics.silhouette_iou
        );
        assert!(!shifted_metrics.silhouette_matches);

        // Input validation checks.
        assert!(compose_beauty_clay_pair(&beauty_opaque, &clay, 0, h, div, 8).is_err());
        assert!(compose_beauty_clay_pair(&beauty_opaque[..4], &clay, w, h, div, 8).is_err());
    }

    #[test]
    fn clay_rasterizer_rejects_negative_ndc_depth_for_zero_to_one_projection() {
        let cfg = ClayShadingConfig::default();
        let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh(45.0_f32.to_radians(), 1.0, 0.1, 20.0);
        let vp = proj * view;

        // Quad strictly between the camera (world z = 3.0) and the near plane (world z = 2.9):
        // view-space z = -0.075 => NDC z ≈ -0.335, which must be clipped under [0, 1] depth.
        let near_clip_pos = [
            Vec3::new(-0.5, -0.5, 2.925),
            Vec3::new(0.5, -0.5, 2.925),
            Vec3::new(0.5, 0.5, 2.925),
            Vec3::new(-0.5, 0.5, 2.925),
        ];
        let near_clip_normals = [Vec3::NEG_Y; 4];
        let quad_indices = [0_u32, 1, 2, 0, 2, 3];

        let clip_center = vp * Vec4::new(0.0, 0.0, 2.925, 1.0);
        let ndc_z_front = clip_center.z / clip_center.w;
        assert!(
            ndc_z_front < 0.0 && ndc_z_front > -1.0,
            "expected negative NDC depth in (-1, 0), got {ndc_z_front}"
        );

        let Ok((front_rgba, front_mask)) = render_clay_mesh_with_mask(
            &near_clip_pos,
            &near_clip_normals,
            &quad_indices,
            64,
            64,
            vp,
            &cfg,
        ) else {
            panic!("clay render should succeed on near-clipped quad");
        };
        assert!(
            front_mask.iter().all(|&m| m == 0),
            "geometry in front of near plane (ndc_z={ndc_z_front}) must not contribute to mask"
        );
        for px in front_rgba.chunks_exact(4) {
            assert_eq!(px, &cfg.bg_rgba);
        }

        // Combined scene: valid bright quad at world z = 0.0 must not be occluded
        // by the closer negative-depth dark quad at world z = 2.925.
        let valid_pos = [
            Vec3::new(-0.5, -0.5, 0.0),
            Vec3::new(0.5, -0.5, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
            Vec3::new(-0.5, 0.5, 0.0),
        ];
        let valid_normals = [Vec3::Y; 4];
        let Ok((alone_rgba, alone_mask)) = render_clay_mesh_with_mask(
            &valid_pos,
            &valid_normals,
            &quad_indices,
            64,
            64,
            vp,
            &cfg,
        ) else {
            panic!("valid quad render should succeed");
        };
        assert!(
            alone_mask.iter().any(|&m| m == 255),
            "valid quad inside [near, far] must render foreground pixels"
        );

        let mut both_pos = valid_pos.to_vec();
        both_pos.extend_from_slice(&near_clip_pos);
        let mut both_normals = valid_normals.to_vec();
        both_normals.extend_from_slice(&near_clip_normals);
        let both_indices = [0_u32, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
        let Ok((both_rgba, both_mask)) = render_clay_mesh_with_mask(
            &both_pos,
            &both_normals,
            &both_indices,
            64,
            64,
            vp,
            &cfg,
        ) else {
            panic!("combined quad render should succeed");
        };
        assert_eq!(both_mask, alone_mask);
        assert_eq!(both_rgba, alone_rgba);

        // Far-clipped quad beyond far=20.0 (view z = -25.0, world z = -22.0) must also be rejected.
        let far_pos = [
            Vec3::new(-5.0, -5.0, -22.0),
            Vec3::new(5.0, -5.0, -22.0),
            Vec3::new(5.0, 5.0, -22.0),
            Vec3::new(-5.0, 5.0, -22.0),
        ];
        let Ok((_far_rgba, far_mask)) = render_clay_mesh_with_mask(
            &far_pos,
            &valid_normals,
            &quad_indices,
            64,
            64,
            vp,
            &cfg,
        ) else {
            panic!("far-clipped quad render should succeed");
        };
        assert!(far_mask.iter().all(|&m| m == 0));
    }
}
