//! Matched offscreen replay. Timing excludes setup, warmup and image readback.

use super::frame::{Frame, capture_pixels, capture_target};
use super::jet_ski_replay::{JetSkiReplay, JetSkiReplayStats};
use serde::Serialize;
use std::time::{Duration, Instant};

const STEP: f64 = 1.0 / 60.0;

#[derive(Debug, Serialize)]
pub struct TimingMs {
    pub min: f64,
    pub median: f64,
    pub p95: f64,
    pub max: f64,
}

impl TimingMs {
    fn from_samples(mut samples: Vec<f64>) -> Self {
        samples.sort_unstable_by(f64::total_cmp);
        let mid = samples.len() / 2;
        let median = if samples.len() % 2 == 0 {
            (samples[mid - 1] + samples[mid]) * 0.5
        } else {
            samples[mid]
        };
        Self {
            min: samples[0],
            median,
            p95: samples[(samples.len() * 95).div_ceil(100) - 1],
            max: samples[samples.len() - 1],
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ViewTiming {
    pub name: String,
    pub samples: u32,
    pub final_time_s: f64,
    pub encode_ms: TimingMs,
    pub latency_ms: TimingMs,
    pub gpu_ms: Option<TimingMs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jet_ski_replay: Option<JetSkiReplayStats>,
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn wait(device: &wgpu::Device) -> Result<(), String> {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|e| format!("GPU completion: {e}"))
}

/// Execute one view at 60 Hz after initializing its camera and water settings.
/// Each measured frame drains the queue, so latency is for one offscreen frame
/// in flight. GPU timestamps, when exposed, span the first compute through the final render pass. The final PNG pixels are read after all timing samples.
pub fn profile_view(
    frame: &mut Frame,
    name: &str,
    warmup: u32,
    frames: u32,
) -> Result<(Vec<u8>, ViewTiming), String> {
    profile_replay(frame, name, warmup, frames, false)
}

/// Use the same capture host with fixed keyboard input and a query result
/// available between every pair of simulated ride steps.
pub fn profile_jet_ski(
    frame: &mut Frame,
    warmup: u32,
    frames: u32,
) -> Result<(Vec<u8>, ViewTiming), String> {
    profile_replay(frame, "Jet ski chase", warmup, frames, true)
}

fn profile_replay(
    frame: &mut Frame,
    name: &str,
    warmup: u32,
    frames: u32,
    ride: bool,
) -> Result<(Vec<u8>, ViewTiming), String> {
    if warmup == 0 || !(1..=wgpu::QUERY_SET_MAX_QUERIES / 2).contains(&frames) {
        return Err(format!(
            "benchmark needs at least 1 warmup frame and 1..={} samples",
            wgpu::QUERY_SET_MAX_QUERIES / 2
        ));
    }
    if !frame.select_view(name, false) {
        return Err(format!("unknown view {name:?}"));
    }
    let mut jet_ski = ride.then(|| JetSkiReplay::begin(frame)).transpose()?;
    let tex = capture_target(frame);
    let view = tex.create_view(&Default::default());
    let device = frame.device().clone();
    let queue = frame.queue().clone();
    let timestamps = device
        .features()
        .contains(wgpu::Features::TIMESTAMP_QUERY)
        .then(|| {
            device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("water benchmark frame times"),
                ty: wgpu::QueryType::Timestamp,
                count: frames * 2,
            })
        });
    frame.render_frame(0.0, &view);
    if jet_ski.is_some() {
        wait(&device)?;
    }
    for _ in 1..warmup {
        if let Some(replay) = &mut jet_ski {
            replay.before_step(frame);
        }
        frame.render_frame(STEP, &view);
        if let Some(replay) = &mut jet_ski {
            wait(&device)?;
            replay.after_step(frame)?;
        }
    }
    wait(&device)?;

    let mut encodes = Vec::with_capacity(frames as usize);
    let mut latencies = Vec::with_capacity(frames as usize);
    for i in 0..frames {
        if let Some(replay) = &mut jet_ski {
            replay.before_step(frame);
        }
        let start = Instant::now();
        frame.render_frame_with_timestamps(STEP, &view, timestamps.as_ref().map(|qs| (qs, i * 2)));
        encodes.push(ms(start.elapsed()));
        wait(&device)?;
        latencies.push(ms(start.elapsed()));
        if let Some(replay) = &mut jet_ski {
            replay.after_step(frame)?;
        }
    }

    let gpu_ms = timestamps
        .as_ref()
        .map(|qs| read_gpu_times(&device, &queue, qs, frames))
        .transpose()?
        .flatten();
    let results = ViewTiming {
        name: name.into(),
        samples: frames,
        final_time_s: frame.elapsed,
        encode_ms: TimingMs::from_samples(encodes),
        latency_ms: TimingMs::from_samples(latencies),
        gpu_ms,
        jet_ski_replay: jet_ski.map(|replay| replay.finish(frame)).transpose()?,
    };
    Ok((capture_pixels(frame, &tex), results))
}

fn read_gpu_times(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    timestamps: &wgpu::QuerySet,
    frames: u32,
) -> Result<Option<TimingMs>, String> {
    let size = u64::from(frames) * 16;
    let resolve = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("water benchmark query resolve"),
        size,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("water benchmark timestamps readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.resolve_query_set(timestamps, 0..frames * 2, &resolve, 0);
    enc.copy_buffer_to_buffer(&resolve, 0, &staging, 0, size);
    queue.submit([enc.finish()]);

    let (send, recv) = std::sync::mpsc::channel();
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = send.send(result);
    });
    wait(device)?;
    recv.recv()
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let data = slice.get_mapped_range().map_err(|e| e.to_string())?;
    let period_ms = f64::from(queue.get_timestamp_period()) / 1_000_000.0;
    let samples = bytemuck::cast_slice::<u8, u64>(&data)
        .chunks_exact(2)
        .map(|pair| pair[1].checked_sub(pair[0]).map(|n| n as f64 * period_ms))
        .collect::<Option<Vec<_>>>();
    Ok(samples
        .filter(|times| period_ms > 0.0 && times.iter().all(|&t| t > 0.0))
        .map(TimingMs::from_samples))
}

#[cfg(test)]
mod tests {
    use super::TimingMs;

    #[test]
    fn timing_summary_uses_median_and_nearest_rank_tail() {
        let timing = TimingMs::from_samples((1..=20).rev().map(f64::from).collect());
        assert_eq!(
            (timing.min, timing.median, timing.p95, timing.max),
            (1.0, 10.5, 19.0, 20.0)
        );
    }
}
