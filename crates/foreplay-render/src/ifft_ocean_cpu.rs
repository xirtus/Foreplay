//! CPU spectral replica of the Neptune IFFT ocean (`neptune::ocean`): samples the
//! same spectrum the GPU cascades synthesise, so gameplay (buoyancy, surfing,
//! cars in the surf) reads the waves you see. Tested against GPU readback.
use neptune::ocean::*;
use std::f32::consts::PI;

// ============================================================================
// 2b. CPU Spectral Field (gameplay buoyancy matched to the GPU IFFT)
// ============================================================================

fn cpu_pcg_hash(v_in: u32) -> u32 {
    let state = v_in.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

fn cpu_rand_uniform01(seed: u32) -> f32 {
    (cpu_pcg_hash(seed) as f32 + 0.5) * (1.0 / 4_294_967_296.0)
}

/// `box_muller_gaussian` of `cs_init_h0_spectrum`, bit-for-bit in its integer part.
fn cpu_box_muller(x: u32, y: u32, cascade: u32, seed_offset: f32) -> [f32; 2] {
    let base = (x + 1)
        .wrapping_mul(1973)
        .wrapping_add((y + 1).wrapping_mul(9277))
        .wrapping_add((cascade + 1).wrapping_mul(26699))
        .wrapping_add((seed_offset as u32).wrapping_mul(104_729));
    let u1 = cpu_rand_uniform01(base).clamp(1e-6, 1.0 - 1e-6);
    let u2 = cpu_rand_uniform01(base ^ 0x9e37_79b9);
    let r = (-2.0 * u1.ln()).sqrt();
    let phi = std::f32::consts::TAU * u2;
    [r * phi.cos(), r * phi.sin()]
}

/// One travelling component of [`IfftOceanCpuField`]:
/// `h = a_h cos(theta) - b_h sin(theta)` with `theta = k.x - omega t`, and the
/// horizontal displacement `D = (a_d cos(theta) - b_d sin(theta)) * k_hat`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IfftCpuComponent {
    pub kx: f32,
    pub kz: f32,
    pub omega: f32,
    pub a_h: f32,
    pub b_h: f32,
    pub a_d: f32,
    pub b_d: f32,
}

/// Displacement of the CPU field at an undisplaced point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct IfftCpuSample {
    /// Horizontal displacement x, height, horizontal displacement z (m).
    pub disp: [f32; 3],
    /// d(height)/dx, d(height)/dz in undisplaced coordinates.
    pub grad: [f32; 2],
    /// Vertical surface velocity d(height)/dt (m/s).
    pub dh_dt: f32,
    /// Horizontal surface orbital velocity (deep-water linear theory, m/s).
    pub flow: [f32; 2],
}

/// CPU evaluation of the same sea [`IfftOceanGpu`] synthesises: the identical
/// JONSWAP/Hasselmann `h0(k)` (same PCG / Box-Muller phases per texel), the
/// same `h0(k) e^(-i w t) + conj(h0(-k)) e^(i w t)` evolution and the same
/// quartic-chop / crest-lean horizontal displacement, summed directly as
/// travelling cosines instead of through an IFFT. Each cascade keeps its
/// strongest components (by amplitude) up to `energy_keep` of the cascade's
/// height variance, so a sample costs a few hundred `sin_cos` and needs no
/// GPU: gameplay (boards, boats, swimmers) rides the surface the renderer
/// draws, at any time `t`, deterministically.
///
/// Samples are in the GPU texture's frame: the texture is sampled at
/// `xz / L` with texel centres, so texel `i` (field position `i L / N`) lands
/// at world `(i + 0.5) L / N`; [`Self::sample_cascade`] applies that shift.
#[derive(Clone, Debug)]
pub struct IfftOceanCpuField {
    pub config: IfftOceanConfig,
    /// Components per cascade.
    pub cascades: [Vec<IfftCpuComponent>; IFFT_CASCADE_COUNT],
    /// Fraction of each cascade's height variance kept.
    pub kept_variance: [f32; IFFT_CASCADE_COUNT],
}

impl IfftOceanCpuField {
    /// Build from the solver configuration. `energy_keep` in `(0, 1]` (e.g.
    /// `0.985`), `max_per_cascade` caps the component count.
    #[must_use]
    pub fn new(config: IfftOceanConfig, energy_keep: f32, max_per_cascade: usize) -> Self {
        let u = config.to_gpu_uniforms(0.0, 0.0);
        let n = u.grid[0];
        let half_n = (n / 2) as i32;
        let wind_u = u.wind_fetch_swell[0];
        let wind_dir = u.wind_fetch_swell[1];
        let fetch_m = u.wind_fetch_swell[2];
        let swell = u.wind_fetch_swell[3];
        let depth_m = u.env_foam[0];
        let g = u.env_foam[1];
        let gamma = u.time_gamma[2];
        let omega_p = 22.0 * ((g * g) / (wind_u * fetch_m)).powf(1.0 / 3.0);
        let mut cascades: [Vec<IfftCpuComponent>; IFFT_CASCADE_COUNT] = Default::default();
        let mut kept_variance = [0.0; IFFT_CASCADE_COUNT];
        for (ci, cp) in u.cascades.iter().enumerate() {
            let [patch_len, k_min, k_max, lambda] = cp.length_k_chop;
            let amp_scale = cp.scale_seed_pad[0];
            let seed_offset = cp.scale_seed_pad[1];
            let dk = std::f32::consts::TAU / patch_len;
            let mut comps: Vec<(f32, IfftCpuComponent)> = Vec::new();
            let mut total = 0.0f64;
            for gy in 0..n {
                for gx in 0..n {
                    let kx = (gx as i32 - half_n) as f32 * dk;
                    let kz = (gy as i32 - half_n) as f32 * dk;
                    let k_len = (kx * kx + kz * kz).sqrt();
                    if k_len < k_min.max(1e-5) || k_len >= k_max {
                        continue;
                    }
                    let kd = (k_len * depth_m).min(20.0);
                    let th = kd.tanh();
                    let omega = (g * k_len * th).sqrt().max(1e-5);
                    let ch = kd.cosh();
                    let sech2 = 1.0 / (ch * ch);
                    let d_omega_dk = g * (th + kd * sech2) / (2.0 * omega);
                    let s_1d = cpu_jonswap_eval(omega, wind_u, fetch_m, gamma, g) * tma_depth_attenuation(omega, depth_m, g);
                    let theta_rel = kz.atan2(kx) - wind_dir;
                    let d_dir = cpu_hasselmann_spread(theta_rel, omega, omega_p, wind_u, swell, g);
                    let s_2d = (s_1d * d_dir * (d_omega_dk / k_len)).max(0.0);
                    // E|h0|^2 = S dk^2 / 2 (neptune cs_init_h0_spectrum); amp_scale carries wave_height_scale.
                    let amp = amp_scale * (0.25 * s_2d).sqrt() * dk;
                    let gauss = cpu_box_muller(gx, gy, ci as u32, seed_offset);
                    let (hr, hi) = (gauss[0] * amp, gauss[1] * amp);
                    if hr == 0.0 && hi == 0.0 {
                        continue;
                    }
                    // height: 2 Re[h0 e^(i theta)]
                    let (a_h, b_h) = (2.0 * hr, 2.0 * hi);
                    // displacement: 2 Re[h0 (lean + i chop) e^(i theta)] * lambda (times k_hat)
                    let chop = quartic_chop_lowpass(k_len);
                    let lean = crest_lean_weight([kx / k_len, kz / k_len], wind_dir, chop);
                    let (fr, fi) = (hr * lean - hi * chop, hr * chop + hi * lean);
                    let c = IfftCpuComponent { kx, kz, omega, a_h, b_h, a_d: 2.0 * fr * lambda, b_d: 2.0 * fi * lambda };
                    let var = 0.5 * (a_h * a_h + b_h * b_h);
                    total += f64::from(var);
                    comps.push((var, c));
                }
            }
            comps.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut acc = 0.0f64;
            let mut keep = Vec::new();
            for (var, c) in comps {
                if keep.len() >= max_per_cascade || (total > 0.0 && acc / total >= f64::from(energy_keep)) {
                    break;
                }
                acc += f64::from(var);
                keep.push(c);
            }
            kept_variance[ci] = if total > 0.0 { (acc / total) as f32 } else { 1.0 };
            cascades[ci] = keep;
        }
        Self { config, cascades, kept_variance }
    }

    /// Sample one cascade at world `xz` (texture frame, see the type docs).
    #[must_use]
    pub fn sample_cascade(&self, cascade: usize, x: f32, z: f32, t: f32) -> IfftCpuSample {
        let n = self.config.grid_size.as_u32() as f32;
        let half_texel = 0.5 * self.config.cascades[cascade].patch_length_m.max(1.0) / n;
        let (x, z) = (x - half_texel, z - half_texel);
        let mut s = IfftCpuSample::default();
        for c in &self.cascades[cascade] {
            let th = c.kx * x + c.kz * z - c.omega * t;
            let (sn, cs) = th.sin_cos();
            let h = c.a_h * cs - c.b_h * sn;
            // dh/dtheta
            let dh = -c.a_h * sn - c.b_h * cs;
            let d = c.a_d * cs - c.b_d * sn;
            let k = (c.kx * c.kx + c.kz * c.kz).sqrt().max(1e-6);
            s.disp[0] += d * c.kx / k;
            s.disp[1] += h;
            s.disp[2] += d * c.kz / k;
            s.grad[0] += dh * c.kx;
            s.grad[1] += dh * c.kz;
            s.dh_dt -= dh * c.omega;
            s.flow[0] += h * c.omega * c.kx / k;
            s.flow[1] += h * c.omega * c.kz / k;
        }
        s
    }

    /// Weighted sum over cascades (`weights[c]` scales cascade `c`).
    #[must_use]
    pub fn sample(&self, x: f32, z: f32, t: f32, weights: [f32; IFFT_CASCADE_COUNT]) -> IfftCpuSample {
        let mut out = IfftCpuSample::default();
        for (c, w) in weights.iter().enumerate() {
            if *w == 0.0 {
                continue;
            }
            let s = self.sample_cascade(c, x, z, t);
            for i in 0..3 {
                out.disp[i] += s.disp[i] * w;
            }
            out.grad[0] += s.grad[0] * w;
            out.grad[1] += s.grad[1] * w;
            out.dh_dt += s.dh_dt * w;
            out.flow[0] += s.flow[0] * w;
            out.flow[1] += s.flow[1] * w;
        }
        out
    }

    /// Total component count (cost of one full [`Self::sample`]).
    #[must_use]
    pub fn component_count(&self) -> usize {
        self.cascades.iter().map(Vec::len).sum()
    }
}

/// `jonswap_eval` of the init shader, line for line.
fn cpu_jonswap_eval(omega: f32, wind_u: f32, fetch_m: f32, gamma: f32, g: f32) -> f32 {
    if omega <= 1e-5 {
        return 0.0;
    }
    let alpha = (0.076 * ((wind_u * wind_u) / (fetch_m * g)).powf(0.22)).clamp(0.001, 0.12);
    let omega_p = 22.0 * ((g * g) / (wind_u * fetch_m)).powf(1.0 / 3.0);
    let sigma = if omega <= omega_p { 0.07 } else { 0.09 };
    let rel = (omega - omega_p) / (sigma * omega_p);
    let peak_exp = (-0.5 * rel * rel).exp();
    let r = omega_p / omega;
    let r2 = r * r;
    let pm_exp = (-1.25 * r2 * r2).exp();
    let omega2 = omega * omega;
    let omega5 = omega2 * omega2 * omega;
    ((alpha * g * g / omega5) * pm_exp * gamma.powf(peak_exp)).max(0.0)
}

/// `hasselmann_spread` of the init shader, line for line.
fn cpu_hasselmann_spread(theta_rel: f32, omega: f32, omega_p: f32, wind_u: f32, swell: f32, g: f32) -> f32 {
    let ratio = (omega / omega_p.max(1e-5)).max(1e-4);
    let s_base = if ratio < 1.0 {
        6.97 * ratio.powf(4.06)
    } else {
        let exp_term = (-2.33 - 1.45 * ((wind_u * omega_p / g) - 1.17)).clamp(-8.0, -0.5);
        9.77 * ratio.powf(exp_term)
    };
    let s_swell = 16.0 * (1.0 / ratio).tanh() * swell * swell;
    let s = (s_base + s_swell).clamp(0.5, 64.0);
    let q_s = (0.5 / PI.sqrt()) * (s + 0.25 + 1.0 / (32.0 * (s + 0.5))).sqrt();
    let c = (0.5 * theta_rel).cos().abs();
    q_s * c.powf(2.0 * s)
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::WgpuRenderDevice;
    #[test]
    fn cpu_spectral_field_matches_gpu_ifft_readback() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else { return };
        let Some(queue) = device_wrap.queue() else { return };
        let mut cfg = IfftOceanConfig { grid_size: IfftGridSize::Size128, wind_speed_mps: 8.5, wind_dir_rad: 2.35, fetch_km: 160.0, swell_factor: 0.45, choppiness: 0.78, depth_m: 45.0, ..IfftOceanConfig::default() };
        cfg.cascades[1].patch_length_m = 67.0;
        let ocean = IfftOceanGpu::new(device, queue, cfg);
        let t = 7.375;
        ocean.step_gpu(device, queue, t, 0.125);
        let rb = ocean.readback_cascade_fields(device, queue).expect("readback");
        let full = IfftOceanCpuField::new(cfg, 1.0, usize::MAX);
        let pruned = IfftOceanCpuField::new(cfg, 0.985, 700);
        let n = 128usize;
        for c in 0..3 {
            let l = cfg.cascades[c].patch_length_m;
            let disp = rb.cascade_displacement(c);
            let (mut err, mut err_p, mut rms) = (0.0f32, 0.0f32, 0.0f32);
            let mut cnt = 0.0;
            for (gx, gy) in [(0usize, 0usize), (5, 9), (31, 64), (77, 12), (100, 101), (127, 63), (64, 64), (13, 120)] {
                // texel centre world position
                let x = (gx as f32 + 0.5) * l / n as f32;
                let z = (gy as f32 + 0.5) * l / n as f32;
                let g = disp[gy * n + gx];
                let s = full.sample_cascade(c, x, z, t);
                let sp = pruned.sample_cascade(c, x, z, t);
                err = err.max((s.disp[1] - g[1]).abs()).max((s.disp[0] - g[0]).abs()).max((s.disp[2] - g[2]).abs());
                err_p = err_p.max((sp.disp[1] - g[1]).abs());
                rms += g[1] * g[1];
                cnt += 1.0;
            }
            let rms = (rms / cnt).sqrt();
            // (cascade 2 reaches the Nyquist row, where the GPU's packed
            // displacement spectrum is not Hermitian and leaks a few mm)
            let tol = if c == 2 { 0.4 } else { 0.01 };
            assert!(err < 1e-3 + rms * tol, "cascade {c}: full CPU field off by {err} (rms {rms})");
            assert!(err_p < 0.02 + rms * 0.25, "cascade {c}: pruned CPU field off by {err_p} (rms {rms})");
        }
        assert!(pruned.component_count() <= 2100);
    }

    /// Deep-water, swell-free sea for the energy checks.
    fn wind_sea(wind_speed_mps: f32, fetch_km: f32, seed: f32) -> IfftOceanConfig {
        let mut cfg = IfftOceanConfig {
            grid_size: IfftGridSize::Size256,
            wind_speed_mps,
            fetch_km,
            swell_factor: 0.0,
            depth_m: 4000.0,
            // The physical sea: height variance = spectrum integral.
            wave_height_scale: 1.0,
            ..IfftOceanConfig::default()
        };
        for (i, c) in cfg.cascades.iter_mut().enumerate() {
            c.seed_offset = seed + 977.0 * i as f32;
        }
        cfg
    }

    /// Height variance of the synthesised field, averaged over four phase
    /// seeds so one random realisation near the spectral peak can't decide.
    fn mean_field_variance(wind_speed_mps: f32, fetch_km: f32) -> f64 {
        let seeds = [17.0f32, 311.0, 4099.0, 65_537.0];
        let mut sum = 0.0f64;
        for seed in seeds {
            let field = IfftOceanCpuField::new(wind_sea(wind_speed_mps, fetch_km, seed), 1.0, usize::MAX);
            for c in field.cascades.iter().flatten() {
                sum += 0.5 * f64::from(c.a_h * c.a_h + c.b_h * c.b_h);
            }
        }
        sum / seeds.len() as f64
    }

    /// `integral S(omega) d(omega)` of the init shader's own JONSWAP x TMA
    /// spectrum over the frequencies the three cascades cover.
    fn spectrum_variance(wind_speed_mps: f32, fetch_km: f32) -> f64 {
        let cfg = wind_sea(wind_speed_mps, fetch_km, 0.0);
        let g = cfg.gravity;
        let k_lo = std::f32::consts::TAU / cfg.cascades[0].patch_length_m;
        let k_hi = cfg.cascades[IFFT_CASCADE_COUNT - 1].k_max;
        let (w0, w1) = ((g * k_lo).sqrt(), (g * k_hi).sqrt());
        let steps = 100_000;
        let dw = (w1 - w0) / steps as f32;
        (0..steps)
            .map(|i| {
                let w = w0 + (i as f32 + 0.5) * dw;
                f64::from(
                    cpu_jonswap_eval(w, wind_speed_mps, fetch_km * 1000.0, cfg.jonswap_gamma, g)
                        * tma_depth_attenuation(w, cfg.depth_m, g)
                        * dw,
                )
            })
            .sum()
    }

    /// Parseval: the height variance of the synthesised sea must equal the
    /// integral of the spectrum it was drawn from. A convention slip in
    /// `h0(k)` (e.g. counting both `h0(k)` and `conj(h0(-k))` at full
    /// amplitude) shows up here as a factor of two.
    #[test]
    fn field_energy_matches_jonswap_spectrum() {
        for (u, f) in [(10.0f32, 20.0f32), (8.0, 10.0), (14.0, 60.0)] {
            let field = mean_field_variance(u, f);
            let spectrum = spectrum_variance(u, f);
            let ratio = field / spectrum;
            assert!(
                (0.8..1.25).contains(&ratio),
                "U={u} m/s, F={f} km: field height variance {field:.4} m^2 is {ratio:.2}x the spectrum's {spectrum:.4} m^2"
            );
        }
    }

    /// Significant wave height of a fetch-limited deep-water sea against the
    /// JONSWAP growth law g Hs / U^2 = 1.6e-3 (g F / U^2)^0.5
    /// (Hasselmann et al. 1973; CERC Shore Protection Manual 1984).
    #[test]
    fn significant_wave_height_follows_jonswap_fetch_law() {
        for (u, f) in [(10.0f32, 20.0f32), (8.0, 10.0), (14.0, 60.0)] {
            let g = 9.81f64;
            let (u, f_m) = (f64::from(u), f64::from(f) * 1000.0);
            let law = 1.6e-3 * (u * u / g) * (g * f_m / (u * u)).sqrt();
            let hs = 4.0 * mean_field_variance(u as f32, f).sqrt();
            let ratio = hs / law;
            assert!(
                (0.7..1.3).contains(&ratio),
                "U={u} m/s, F={f} km: Hs {hs:.2} m is {ratio:.2}x the fetch law's {law:.2} m"
            );
        }
    }

    /// The CPU field against the GPU IFFT at every texel (not a handful),
    /// displacement x, height and z, for the two cascades whose band stays
    /// below Nyquist at 64^2 (cascade 2 reaches the Nyquist row; see
    /// `cpu_spectral_field_matches_gpu_ifft_readback`).
    #[test]
    fn gpu_ifft_matches_cpu_field_at_every_texel() {
        let device_wrap = WgpuRenderDevice::new_or_fallback();
        let Some(device) = device_wrap.device() else { return };
        let Some(queue) = device_wrap.queue() else { return };
        let cfg = IfftOceanConfig { grid_size: IfftGridSize::Size64, wind_speed_mps: 12.0, fetch_km: 90.0, depth_m: 30.0, ..IfftOceanConfig::default() };
        let ocean = IfftOceanGpu::new(device, queue, cfg);
        let t = 4.25;
        ocean.step_gpu(device, queue, t, 0.125);
        let rb = ocean.readback_cascade_fields(device, queue).expect("readback");
        let cpu = IfftOceanCpuField::new(cfg, 1.0, usize::MAX);
        let n = 64usize;
        for c in 0..2 {
            let l = cfg.cascades[c].patch_length_m;
            let gpu = rb.cascade_displacement(c);
            let (mut err, mut sq) = (0.0f32, 0.0f64);
            for gy in 0..n {
                for gx in 0..n {
                    let x = (gx as f32 + 0.5) * l / n as f32;
                    let z = (gy as f32 + 0.5) * l / n as f32;
                    let g = gpu[gy * n + gx];
                    let s = cpu.sample_cascade(c, x, z, t);
                    for (cpu_d, gpu_d) in s.disp.iter().zip(g) {
                        err = err.max((cpu_d - gpu_d).abs());
                    }
                    sq += f64::from(g[1] * g[1]);
                }
            }
            let rms = (sq / (n * n) as f64).sqrt() as f32;
            assert!(rms > 1e-4, "cascade {c}: GPU field is flat");
            assert!(err < 1e-3 + 0.01 * rms, "cascade {c}: worst texel off by {err} m (height rms {rms} m)");
        }
    }

}
