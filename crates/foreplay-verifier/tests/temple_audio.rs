// SPDX-License-Identifier: GPL-3.0-only
//! Run with cargo test --release --offline --locked --jobs 2 -p foreplay-verifier
//! --test temple_audio -- --include-ignored --nocapture
//!
//! Compare contiguous 48 kHz mono samples from the production GPU mixer against
//! an f64 oscillator model. The authored coefficients are inputs on both sides.
//! The second reference drives the shipped wood and stone modes from an
//! independent nodal finite-element simulation. No coefficient overrides.
//! No device playback, listening test or CPAL is involved.

#[path = "temple_audio/bar.rs"]
mod bar;

use foreplay_render::{
    temple_dispatch::{TEMPLE_SEED, TempleProfile, TempleRenderer},
    temple_gpu::{AUDIO_SAMPLES, TempleFrame, pack_banks},
};
use std::f64::consts::TAU;

const RATE: usize = 48_000;
const INITIAL_TRACE: usize = 20_480;
// Cross four stride boundaries including the first dropped GPU tail.
const SAMPLES: usize = 4 * INITIAL_TRACE;
const DRIVE: f32 = 0.625;
const IMPACT: f32 = 0.75;

// Integer sample positions avoid the shader's f32 frame/phase arithmetic.
// Return the mix without explicit impact and the additional modal PCM.
fn oracle(wood: bool) -> (Vec<f64>, Vec<f64>) {
    oscillator(&pack_banks(TEMPLE_SEED), wood, true)
}

fn oscillator(banks: &[u32; 8192], wood: bool, carry: bool) -> (Vec<f64>, Vec<f64>) {
    let param = |i: usize| f64::from(f32::from_bits(banks[7680 + i]));
    let drive = f64::from(DRIVE);
    (0..SAMPLES)
        .map(|i| {
            let seconds = |n: usize| n as f64 / RATE as f64;
            let time = seconds(i);
            let age = seconds(i % STRIDE);
            let beat = i / 16_000 % 16;
            let offset = seconds(i % 16_000);
            let u = 3.0 * offset;
            let score = (0..4)
                .map(|channel| {
                    let index = 384 + 2 * (channel * 16 + beat);
                    param(index + 1) * (param(index) * offset).sin()
                })
                .sum::<f64>()
                * (-(-34.0 * u).exp_m1())
                * (1.0 - u).powi(2)
                * (0.76 + 0.24 * drive);

            let (mut surf, mut modes) = (0.0, 0.0);
            for j in 0..32 {
                let k = 128 + 8 * j;
                let voice = |t: f64| {
                    let phase = param(k) * t + param(k + 1);
                    let split = param(k + 7);
                    param(k + 3)
                        * ((1. - split) * phase.sin() + split * (param(k + 5) * phase).sin())
                };
                match j % 3 {
                    2 => {
                        surf += voice(time)
                            * (param(k + 4) + param(k + 6) * (1.1 * time + j as f64).sin())
                    }
                    material if material == usize::from(wood) => {
                        // Re-evaluate the complete impulse train in absolute
                        // sample time without the shader's packed recurrence.
                        let first = if carry { 0 } else { i / STRIDE };
                        for n in first..=i / STRIDE {
                            let elapsed = seconds(i - n * STRIDE);
                            modes += voice(elapsed) * (-param(k + 2) * elapsed).exp();
                        }
                    }
                    _ => {}
                }
            }
            let stride = 0.65 * drive * (-(-1300.0 * age).exp_m1()) * (1.0 - age / 0.4);
            let ambient = score + surf + stride * modes;
            let impact = f64::from(IMPACT) * modes;
            // Linear subtraction is meaningful only in the absence of clipping.
            assert!(ambient.abs() < 1.0 && (ambient + impact).abs() < 1.0);
            (ambient, impact)
        })
        .unzip()
}

fn capture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &TempleRenderer,
    wood: bool,
    impact: f32,
) -> Vec<f64> {
    let block = renderer.audio().size();
    assert_eq!(block, (AUDIO_SAMPLES * 4) as u64);
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Temple contiguous PCM"),
        size: (SAMPLES * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    for i in (0..SAMPLES).step_by(AUDIO_SAMPLES) {
        let frame = TempleFrame {
            width: 16,
            height: 16,
            hero_z: if wood { 0.0 } else { -20.0 },
            drive: DRIVE,
            impact,
            time: i as f32 / RATE as f32,
            ..Default::default()
        };
        // encode queues a uniform write. Submit before changing that uniform.
        let mut encoder = device.create_command_encoder(&Default::default());
        renderer.encode(queue, &mut encoder, &frame, None).unwrap();
        encoder.copy_buffer_to_buffer(renderer.audio(), 0, &staging, (4 * i) as u64, block);
        queue.submit([encoder.finish()]);
    }
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| tx.send(result).unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let bytes = slice.get_mapped_range().unwrap();
    let pcm: Vec<f64> = bytemuck::cast_slice::<_, f32>(&bytes)
        .iter()
        .copied()
        .map(f64::from)
        .collect();
    assert!(pcm.iter().all(|s| s.is_finite() && s.abs() < 1.0));
    pcm
}

// Sum Hann-windowed power in 24 conventional critical bands (Hz). The
// broadband PCM check also covers frequencies beyond the 15.5 kHz edge.
const EDGES: [usize; 24] = [
    100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700,
    4400, 5300, 6400, 7700, 9500, 12000, 15500,
];
const N: usize = 2048;

fn spectrum(samples: &[f64]) -> [f64; 24] {
    let mut power = [0.0; 24];
    let mut fft = [(0.0, 0.0); N];
    for window in samples.windows(N).step_by(N / 2) {
        for (i, &x) in window.iter().enumerate() {
            let j = i.reverse_bits() >> (usize::BITS - N.ilog2());
            fft[j] = (0.5 * x * (1.0 - (TAU * i as f64 / N as f64).cos()), 0.0);
        }
        for shift in 0..N.ilog2() {
            let half = 1 << shift;
            for i in 0..half {
                let (s, c) = (-TAU * i as f64 / (2 * half) as f64).sin_cos();
                for k in (i..N).step_by(2 * half) {
                    let (a, b) = fft[k];
                    let (x, y) = fft[k + half];
                    let (u, v) = (x * c - y * s, x * s + y * c);
                    fft[k] = (a + u, b + v);
                    fft[k + half] = (a - u, b - v);
                }
            }
        }
        for (k, &(x, y)) in fft[..N / 2].iter().enumerate() {
            let band = EDGES.partition_point(|hz| hz * N <= k * RATE);
            if band == EDGES.len() {
                break;
            }
            power[band] += (x * x + y * y) * if k == 0 { 1.0 } else { 2.0 };
        }
    }
    power
}

fn frozen_block(samples: &[f64]) -> bool {
    samples
        .chunks_exact(AUDIO_SAMPLES)
        .zip(samples.chunks_exact(AUDIO_SAMPLES).skip(1))
        .any(|(a, b)| a == b)
}

fn bark_distance(actual: &[f64], expected: &[f64]) -> (f64, usize) {
    assert_eq!(actual.len(), expected.len());
    assert!(actual.iter().chain(expected).all(|v| v.is_finite()));
    let reference = spectrum(expected);
    let observed = spectrum(actual);
    // A common -60 dB floor relative to the strongest reference band keeps
    // nearly silent bands finite and still penalizes spurious excess power.
    let floor = reference.iter().copied().fold(0.0, f64::max) * 1e-6;
    assert!(floor > 0.0);
    let active = reference.iter().filter(|&&p| p > floor).count();
    let bark = reference
        .iter()
        .zip(observed)
        .map(|(&r, a)| 10.0 * (a.max(floor) / r.max(floor)).log10().abs())
        .fold(0.0, f64::max);
    (bark, active)
}

fn compare(label: &str, actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), SAMPLES);
    assert_eq!(expected.len(), SAMPLES);
    check_trace(label, &actual[..INITIAL_TRACE], &expected[..INITIAL_TRACE]);
    check_trace(label, actual, expected);
}

fn check_trace(label: &str, actual: &[f64], expected: &[f64]) {
    assert!(!frozen_block(actual), "{label} frozen block");
    let mut peak: f64 = 0.0;
    let mut seam: f64 = 0.0;
    let mut energy = 0.0;
    let mut error = 0.0;
    for i in 0..actual.len() {
        energy += expected[i].powi(2);

        let delta = actual[i] - expected[i];
        peak = peak.max(delta.abs());
        error += delta * delta;
        if i > 0 && i.is_multiple_of(AUDIO_SAMPLES) {
            seam = seam.max((delta - (actual[i - 1] - expected[i - 1])).abs());
        }
    }
    assert!(energy > 1e-6 && error.is_finite());
    let snr = 10.0 * (energy / error).log10();
    let (bark, active) = bark_distance(actual, expected);
    let stride_jump = (STRIDE..actual.len())
        .step_by(STRIDE)
        .map(|i| (actual[i] - actual[i - 1]).abs())
        .fold(0., f64::max);
    let frames = actual.len();
    println!(
        "{label} {frames} samples: max stride jump {stride_jump:.6}, SNR {snr:.2} dB, peak {peak:.7}, seam error {seam:.7}, max Bark {bark:.5} dB ({active}/24 above floor)"
    );
    assert!(
        snr >= 65.0 && peak < 0.0002 && seam < 0.0002 && bark <= 1.5,
        "{label}"
    );
}

#[test]
fn analytic_trace_has_distinct_materials_and_resolved_pitch() {
    let tone: Vec<_> = (0..N)
        .map(|i| (TAU * 1000.0 * i as f64 / RATE as f64).sin())
        .collect();
    let bands = spectrum(&tone);
    assert!(bands[8] > 0.999 * bands.iter().sum::<f64>());
    let stone = oracle(false).1;
    let wood = oracle(true).1;
    // The high stone modes extend past 2 kHz. All wood modes are below
    // 1.5 kHz. Compare fractions to avoid dependence on overall loudness.
    let high_fraction = |pcm: &[f64]| {
        // Inspect only the initial decay, before the second impulse.
        let bands = spectrum(&pcm[..16_384]);
        bands[13..].iter().sum::<f64>() / bands.iter().sum::<f64>()
    };
    let (hard, soft) = (high_fraction(&stone), high_fraction(&wood));
    println!("Fraction above 2 kHz during initial decay: stone {hard:.8}, wood {soft:.8}");
    assert!(hard > 0.001 && soft < 0.0001);
    assert!(!frozen_block(&stone));
    let mut frozen = stone;
    frozen.copy_within(0..AUDIO_SAMPLES, AUDIO_SAMPLES);
    assert!(frozen_block(&frozen));
}

const STRIDE: usize = RATE * 2 / 5;
fn compare_response(label: &str, actual: &[f64], reference: &[f64]) {
    compare(label, actual, reference);
    // The sensor and strike are two elements apart. A physical impact
    // cannot jump the displacement at this pickup.
    for i in (STRIDE..SAMPLES).step_by(STRIDE) {
        assert!(
            (actual[i] - actual[i - 1]).abs() < 0.0002,
            "{label} jump at {i}"
        );
    }
}

#[test]
fn finite_element_projection_and_negative_controls() {
    assert!(STRIDE.is_multiple_of(AUDIO_SAMPLES));
    let bank = pack_banks(TEMPLE_SEED);
    for (wood, material, bar) in [(false, "stone", bar::STONE), (true, "wood", bar::WOOD)] {
        let reference = bar.reference(16);
        let coarse = bar.reference(8);
        let (difference, active) = bark_distance(&coarse, &reference);
        assert!(
            active >= 8 && difference < 0.01,
            "underresolved {material}: {difference} dB ({active} bands)"
        );
        let candidate = oscillator(&bank, wood, true).1;
        compare_response(&format!("FEM CPU {material}"), &candidate, &reference);
        // Negative control: discarding the first strike's tail resets the
        // pickup to zero. Detect that phase break against the nodal solver.
        let reset = oscillator(&bank, wood, false).1;
        let jump_error = ((reset[STRIDE] - reset[STRIDE - 1])
            - (reference[STRIDE] - reference[STRIDE - 1]))
            .abs();
        assert!(jump_error > 0.0002, "missing ring-down was not detected");
        println!(
            "{material}: FEA step refinement {difference:.6} dB, omitted tail error {jump_error:.6}"
        );
        let mut broken = bank;
        broken[7808 + usize::from(wood) * 8 + 3] = 0;
        assert!(
            bark_distance(&oscillator(&broken, wood, true).1, &reference).0 > 1.5,
            "missing fundamental was not detected"
        );
    }
}

#[test]
#[ignore = "requires a physical GPU. Run with --include-ignored"]
fn contiguous_temple_soundtrack() {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    if cfg!(target_os = "macos") {
        desc.backends = wgpu::Backends::METAL;
    }
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        apply_limit_buckets: false,
        ..Default::default()
    }))
    .unwrap();
    let info = adapter.get_info();
    assert_ne!(info.device_type, wgpu::DeviceType::Cpu);
    println!(
        "{:?} {} {SAMPLES} samples per trace",
        info.backend, info.name
    );
    let references =
        [(false, "stone", bar::STONE), (true, "wood", bar::WOOD)].map(|(wood, name, bar)| {
            let reference = bar.reference(16);
            (wood, name, reference)
        });
    for profile in [TempleProfile::Split, TempleProfile::Full] {
        if profile.workgroup_bytes() > adapter.limits().max_compute_workgroup_storage_size {
            assert_eq!(profile, TempleProfile::Full);
            println!("Full unsupported");
            continue;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits {
                max_compute_workgroup_storage_size: profile.workgroup_bytes(),
                ..Default::default()
            },
            ..Default::default()
        }))
        .unwrap();
        let renderer = TempleRenderer::new(&device, profile, 16, 16, TEMPLE_SEED).unwrap();
        for &(wood, material, ref reference) in &references {
            let label = format!("{profile:?} {material}");
            let (bed, impact) = oracle(wood);
            let ambient = capture(&device, &queue, &renderer, wood, 0.0);
            let full = capture(&device, &queue, &renderer, wood, IMPACT);
            let expected: Vec<_> = bed.iter().zip(&impact).map(|(a, b)| a + b).collect();
            let isolated: Vec<_> = full.iter().zip(&ambient).map(|(a, b)| a - b).collect();
            compare(&format!("{label} mix"), &full, &expected);
            compare(&format!("{label} modal"), &isolated, &impact);
            compare_response(&format!("{label} FEM"), &isolated, reference);
        }
    }
}
