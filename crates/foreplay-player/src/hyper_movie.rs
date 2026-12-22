// SPDX-License-Identifier: MPL-2.0
//! Optional offline walkthrough recorder. Captures the actual renderer and
//! step-synchronous stereo mixer. A frame contains four simulation steps at
//! 120 Hz. No persistent game state, preview images or raw video are needed.
use super::*;
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    process::{Command as Process, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};
const RATE: u32 = 48_000;
const STEP: u32 = 4;
const FPS: u32 = 120 / STEP;

/// A directory made by this invocation. All scratch files have fixed names
/// and are created underneath the directory without replacing an input.
struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        for f in ["sound.pcm", "picture.mp4", "walkthrough.mp4"] {
            let _ = fs::remove_file(self.0.join(f));
        }
        let _ = fs::remove_dir(&self.0);
    }
}
impl Stage {
    fn new(file: &Path) -> Result<Self, String> {
        if file.extension().and_then(|s| s.to_str()) != Some("mp4")
            || file.symlink_metadata().is_ok()
        {
            return Err("Choose a new output file ending in .mp4".into());
        }
        let parent = file.parent().ok_or("Missing output directory")?;
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let dir = parent.join(format!(".foreplay-video-{stamp}"));
        fs::create_dir(&dir).map_err(|e| e.to_string())?;
        Ok(Self(dir))
    }
}

pub(crate) fn record(config: Options, file: &Path) -> Result<(), String> {
    let walk = config
        .walk
        .ok_or("Choose one guided walk when recording, such as --expedition")?;
    let output = std::path::absolute(file).map_err(|e| e.to_string())?;
    let stage = Stage::new(&output)?;
    let sound_path = stage.0.join("sound.pcm");
    let picture = stage.0.join("picture.mp4");
    let video = stage.0.join("walkthrough.mp4");
    let mut sound = BufWriter::new(File::create_new(&sound_path).map_err(|e| e.to_string())?);
    let gpu = foreplay_render::WgpuRenderDevice::new_or_fallback();
    let d = gpu.device().ok_or("No device for video")?;
    let q = gpu.queue().ok_or("Missing video queue")?;
    let target = hyper_draw::target(d, 1280, 720);
    let mut view = View::new(d, q, TextureFormat::Rgba8Unorm, config)?;
    let tour = view.tour.as_ref().ok_or("Missing input tape")?;
    let steps = tour.tape.len() as u32;
    let last = tour.stages.last().ok_or("No walkthrough")?;
    let digest = last.2;
    if steps != last.0 || steps == 0 || steps > 120 * 300 || !steps.is_multiple_of(STEP) {
        return Err("Invalid walkthrough duration".into());
    }
    let mut encoder = Process::new("ffmpeg")
        .args([
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            "1280x720",
            "-r",
            &FPS.to_string(),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "3",
        ])
        .arg(&picture)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("Start ffmpeg for local recording. {e}"))?;
    let mut peak = 0f32;
    let mut encoded = 0u32;
    let render = (|| -> Result<(), String> {
        let mut pipe = encoder.stdin.take().ok_or("Missing video pipe")?;
        for step in 1..=steps {
            view.simulate(1. / 120.)?;
            if step != view.walk_tick() {
                return Err("Walkthrough tick drift".into());
            }
            if let Some(audio) = &mut view.sound {
                let opts = &view.prefs.live.options;
                for _ in 0..RATE / 120 {
                    let frame = audio.mix(
                        RATE,
                        [0., opts.master * opts.effects, opts.master * opts.speech],
                    );
                    for value in frame {
                        if !value.is_finite() {
                            return Err("Invalid local audio frame".into());
                        }
                        peak = peak.max(value.abs());
                        let sample = (value.clamp(-1., 1.) * 32767.).round() as i16;
                        sound
                            .write_all(&sample.to_le_bytes())
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
            if step.is_multiple_of(STEP) {
                view.paint(d, q, &target)?;
                let frame = hyper_draw::pixels(d, q, &target)?;
                if frame.len() != 1280 * 720 * 4 {
                    return Err("Unexpected image size".into());
                }
                pipe.write_all(&frame)
                    .map_err(|e| format!("Video encoder stopped. {e}"))?;
                encoded += 1;
            }
        }
        if view.tour.is_some() || view.game.digest() != digest || encoded * STEP != steps {
            return Err("Did not reproduce the expected walkthrough".into());
        }
        sound.flush().map_err(|e| e.to_string())?;
        Ok(())
    })();
    let status = encoder.wait().map_err(|e| e.to_string())?;
    render?;
    if !status.success() {
        return Err(format!("ffmpeg returned {status}"));
    }
    let mut mux = Process::new("ffmpeg");
    mux.args(["-nostdin", "-hide_banner", "-loglevel", "error", "-n", "-i"])
        .arg(&picture);
    if view.sound.is_some() {
        if peak == 0.
            || fs::metadata(&sound_path).map_err(|e| e.to_string())?.len()
                != u64::from(steps) * u64::from(RATE / 120) * 4
        {
            return Err("Incomplete or silent sound render".into());
        }
        mux.args(["-f", "s16le", "-ar", &RATE.to_string(), "-ac", "2", "-i"])
            .arg(&sound_path)
            .args(["-c:a", "aac", "-b:a", "160k"]);
    }
    let ok = mux
        .args(["-c:v", "copy", "-movflags", "+faststart"])
        .arg(&video)
        .status()
        .map_err(|e| e.to_string())?;
    if !ok.success() {
        return Err("Cannot write movie".into());
    }
    // Same-filesystem exclusive publish. A second process creating the output
    // between validation and muxing must always win.
    fs::hard_link(&video, &output).map_err(|e| format!("Publish completed recording. {e}"))?;
    println!(
        "{walk:?}   {encoded} frames at {FPS} fps   {steps} ticks   {digest:016x}   peak {peak:.4}   {}",
        output.display()
    );
    Ok(())
}
