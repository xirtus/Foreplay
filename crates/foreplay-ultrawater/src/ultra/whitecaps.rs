//! uw4-beyond: whitecap coverage calibrated to the wind.
//!
//! Upstream draws deep-water whitecaps where the FFT's Jacobian memory
//! (`turbulence`, displacement `.w`: the running minimum of the surface
//! Jacobian, recovering at `foamRecovery` per second) falls below a fixed
//! art bias (`foamParams.x` = 0.05). At its 9 m/s wind that leaves the open
//! sea almost foam-free, while the sea state it simulates (Beaufort 5) is
//! "many white horses".
//!
//! Here the bias follows the measured whitecap fraction of Monahan &
//! O'Muircheartaigh (1980), `W = 3.84e-6 * U10^3.41` (0.69 % at 9 m/s;
//! active plus decaying whitecaps). Every `PERIOD` frames the three
//! displacement cascades' turbulence (mip 0) is read back asynchronously;
//! the cascades are independent fields, so `jac = t0 + t1 + t2 - 2` (the
//! fragment shader's sum in deep water) is sampled with independent random
//! texels per cascade, and the bias is set so that the share of sea with
//! foam opacity >= 0.5 (`(bias - jac) * scale >= 0.5`) is `W`. The memory
//! term means the calibrated foam also leaves decaying patches behind each
//! breaking crest instead of flashing only at the crest.

use crate::water::ocean_sim::{OceanSim, DISP_LAYERS, N};
use std::sync::{Arc, Mutex};

/// Frames between calibrations.
pub const PERIOD: u32 = 30;
const SAMPLES: usize = 65_536;

/// Monahan & O'Muircheartaigh (1980) whitecap fraction for a 10 m wind (m/s).
pub fn monahan_coverage(u10: f32) -> f32 {
    3.84e-6 * u10.max(0.0).powf(3.41)
}

/// IEEE binary16 -> f32.
fn f16(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => s * f32::INFINITY,
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// The bias that gives `coverage` of foam opacity >= 0.5 for the Jacobian
/// samples `jac` (opacity = `(bias - jac) * scale`). Sorts `jac`.
pub fn bias_for_coverage(jac: &mut [f32], coverage: f32, scale: f32) -> f32 {
    jac.sort_by(|a, b| a.total_cmp(b));
    let i = ((coverage as f64 * jac.len() as f64) as usize).min(jac.len() - 1);
    jac[i] + 0.5 / scale
}

pub struct Whitecaps {
    buffer: wgpu::Buffer,
    /// None = idle; Some(None) = copy encoded / mapping; Some(Some(ok)) = mapped.
    state: Arc<Mutex<Option<Option<bool>>>>,
    copy_encoded: bool,
    frame: u32,
    rng: u64,
    /// The calibrated `foamParams.x`; `None` until the first readback.
    pub bias: Option<f32>,
    /// Upstream bias limits the calibration may not leave.
    pub min_bias: f32,
    pub max_bias: f32,
}

impl Whitecaps {
    pub fn new(device: &wgpu::Device) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uw4-whitecaps-readback"),
            size: (N * N * 8 * DISP_LAYERS) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self { buffer, state: Arc::new(Mutex::new(None)), copy_encoded: false, frame: 0, rng: 0x9e37_79b9_7f4a_7c15, bias: None, min_bias: -0.5, max_bias: 0.9 }
    }

    /// A camera cut cleared the foam memory: recalibrate from scratch.
    pub fn reset(&mut self) {
        self.frame = 0;
        self.bias = None;
    }

    /// After `ocean.encode`: every `PERIOD` frames copy the new turbulence.
    pub fn encode_copy(&mut self, enc: &mut wgpu::CommandEncoder, ocean: &OceanSim) {
        self.frame += 1;
        if !self.frame.is_multiple_of(PERIOD) || self.state.lock().unwrap().is_some() {
            return;
        }
        enc.copy_texture_to_buffer(
            ocean.current_disp_texture().as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &self.buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(N * 8), rows_per_image: Some(N) } },
            wgpu::Extent3d { width: N, height: N, depth_or_array_layers: DISP_LAYERS },
        );
        self.copy_encoded = true;
    }

    /// After the frame's submit.
    pub fn after_submit(&mut self) {
        if !std::mem::take(&mut self.copy_encoded) {
            return;
        }
        *self.state.lock().unwrap() = Some(None);
        let st = self.state.clone();
        self.buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| *st.lock().unwrap() = Some(Some(r.is_ok())));
    }

    /// Harvest a finished readback (non-blocking; the frame polls the device)
    /// and return the new bias for `wind_speed` and the opacity `scale`.
    pub fn poll(&mut self, wind_speed: f32, scale: f32) -> Option<f32> {
        let ok = match *self.state.lock().unwrap() {
            Some(Some(ok)) => ok,
            _ => return None,
        };
        if ok {
            let mut jac = Vec::with_capacity(SAMPLES);
            {
                let data = self.buffer.slice(..).get_mapped_range().expect("map whitecaps");
                let texels: &[u16] = bytemuck::cast_slice(&data);
                let layer = (N * N * 4) as usize;
                for _ in 0..SAMPLES {
                    let mut sum = -2.0;
                    for c in 0..DISP_LAYERS as usize {
                        self.rng ^= self.rng << 13;
                        self.rng ^= self.rng >> 7;
                        self.rng ^= self.rng << 17;
                        let t = (self.rng % (N * N) as u64) as usize;
                        sum += f16(texels[c * layer + t * 4 + 3]);
                    }
                    jac.push(sum);
                }
            }
            let b = bias_for_coverage(&mut jac, monahan_coverage(wind_speed), scale).clamp(self.min_bias, self.max_bias);
            if std::env::var_os("UW4_DEBUG").is_some() {
                let up = jac.iter().filter(|&&j| (0.05 - j) * scale >= 0.5).count() as f32 / jac.len() as f32;
                eprintln!("whitecaps: frame {} jac p1 {:.3} p50 {:.3}; upstream coverage {:.4}%, target {:.3}% -> bias {b:.3}", self.frame, jac[jac.len() / 100], jac[jac.len() / 2], up * 100.0, monahan_coverage(wind_speed) * 100.0);
            }
            // Settle without popping: half-way per calibration after the first.
            self.bias = Some(match self.bias {
                Some(prev) => prev + 0.5 * (b - prev),
                None => b,
            });
        }
        self.buffer.unmap();
        *self.state.lock().unwrap() = None;
        self.bias
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monahan_at_beaufort_5() {
        assert!((monahan_coverage(9.0) - 0.0069).abs() < 2e-4);
        assert!(monahan_coverage(5.0) < 0.001 && monahan_coverage(15.0) > 0.03);
    }

    #[test]
    fn bias_hits_coverage() {
        let mut j: Vec<f32> = (0..1000).map(|i| i as f32 / 1000.0).collect();
        let b = bias_for_coverage(&mut j, 0.01, 1.3);
        let cov = j.iter().filter(|&&x| (b - x) * 1.3 >= 0.5 - 1e-6).count();
        assert!((10..=12).contains(&cov), "{cov}");
        assert_eq!(f16(0x3c00), 1.0);
        assert_eq!(f16(0xc000), -2.0);
    }
}
