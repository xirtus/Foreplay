//! Embedded play: run the island game inside another program's window.
//!
//! The desktop build plays through winit ([`super::app::run_window`]). Hosts
//! that own their window, input and sound themselves (a SexOS program on the
//! `x86_64-sex-std` target, an editor viewport, a test harness) drive a
//! [`HostSession`] instead:
//!
//! ```ignore
//! let mut s = HostSession::new(&args)?;          // same flags as the binary
//! loop {
//!     s.input().key(Key::W, held_w);               // keys, buttons, mouse
//!     let img = s.frame(dt_seconds)?;              // RGBA8, s.size()
//!     present(img.as_raw());
//!     let n = s.audio(&mut buf);                   // stereo f32 frames
//! }
//! ```
//!
//! The session runs the same fixed 120 Hz clock, input map, plugin gate and
//! dynamic resolution as the window, renders offscreen with wgpu and reads the
//! frame back, so a host only needs a pixel blit. Fewer copies (a shared
//! swapchain image) can come later without changing this API.

use super::app::{DynRes, InputState, TICK};
use super::game::IslandGame;
use super::Game;
use crate::launch::{island_game, play_scene, project_options, LaunchOptions, PluginGate};
use crate::render::Renderer;
use crate::scene::Scene;
use std::path::Path;
use std::sync::Arc;

pub use super::app::{Key, Mouse};

/// The most ticks one [`HostSession::frame`] runs (a long hitch slows the
/// game down instead of spiralling), as in the window loop.
const MAX_TICKS: u32 = 24;

/// One island game played inside a host program.
pub struct HostSession {
    /// Kept alive for the renderer and the game.
    #[allow(dead_code)]
    scene: Arc<Scene>,
    game: PluginGate<IslandGame>,
    renderer: Renderer,
    input: InputState,
    opts: LaunchOptions,
    dynres: DynRes,
    width: u32,
    height: u32,
    t: f64,
    acc: f64,
    fps_ema: f32,
    image: image::RgbaImage,
}

impl std::fmt::Debug for HostSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostSession").field("size", &(self.width, self.height)).field("t", &self.t).finish()
    }
}

impl HostSession {
    /// Build the island and the renderer. `args` takes the binary's flags
    /// (`--spawn`, `--width`, `--height`, `--scale`, `--budget-ms`,
    /// `--fixed-res`, `--time`, `--weather` ...) plus `--project
    /// Game.fpproject`, whose launch block and plugin list apply first.
    pub fn new(args: &[String]) -> Result<Self, String> {
        crate::gpu_skin::enable_from_env();
        let mut s = Self::new_inner(args)?;
        // weather flags from this list, not the host process's own arguments
        s.game.inner.alive.weather = super::weather::WeatherSystem::from_arg_list(args);
        // frames come back one late while the next renders (`FP_READBACK_SYNC=1`: wait for each)
        s.renderer.pipelined_readback = std::env::var("FP_READBACK_SYNC").map_or(true, |v| v == "0");
        Ok(s)
    }

    fn new_inner(args: &[String]) -> Result<Self, String> {
        let mut rest = Vec::new();
        let mut project = None;
        let mut i = 0;
        while i < args.len() {
            if args[i] == "--project" {
                project = args.get(i + 1).cloned();
                i += 2;
                continue;
            }
            rest.push(args[i].clone());
            i += 1;
        }
        let opts = match project {
            Some(p) => project_options(Path::new(&p), &rest)?.2,
            None => LaunchOptions { play: true, ..Default::default() }.with_args(&rest),
        };
        Self::with_options(opts)
    }

    /// Build from explicit options.
    pub fn with_options(opts: LaunchOptions) -> Result<Self, String> {
        let scene = Arc::new(play_scene());
        let renderer = Renderer::new(&scene).map_err(|e| format!("renderer: {e:?}"))?;
        let mut game = island_game(scene.clone(), &opts);
        // the host plays the sound: never open the machine's output device
        game.inner.alive.audio.use_virtual();
        let mut renderer = renderer;
        renderer.live_ocean = true;
        renderer.prepare_overlays(&mut game.overlays());
        let (width, height) = (opts.width.unwrap_or(1280), opts.height.unwrap_or(720));
        let dynres = DynRes::new(opts.budget_ms.unwrap_or(16.7), 0.5, opts.render_scale);
        Ok(Self {
            scene,
            game,
            renderer,
            input: InputState::new(),
            opts,
            dynres,
            width,
            height,
            t: 0.0,
            acc: 0.0,
            fps_ema: 60.0,
            image: image::RgbaImage::new(1, 1),
        })
    }

    /// Keys, mouse buttons and mouse motion for the next ticks.
    pub fn input(&mut self) -> &mut InputState {
        &mut self.input
    }

    /// The host's window changed size (pixels).
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
    }

    /// Output size in pixels.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Game time (s).
    pub fn time(&self) -> f64 {
        self.t
    }

    /// Advance by `dt` wall-clock seconds (whole 120 Hz ticks, the rest is
    /// carried) and render one frame. Returns RGBA8 pixels, row-major,
    /// [`Self::size`] big.
    pub fn frame(&mut self, dt: f64) -> &image::RgbaImage {
        let dt = dt.clamp(0.0, 0.25);
        self.acc += dt;
        let mut ticks = 0;
        while self.acc >= TICK && ticks < MAX_TICKS {
            let input = self.input.take_tick();
            self.t += TICK;
            self.game.step_120hz(&input, self.t as f32);
            self.acc -= TICK;
            ticks += 1;
        }
        if ticks == MAX_TICKS {
            self.acc = self.acc.min(TICK);
        }
        let ms = dt as f32 * 1000.0;
        if ms > 0.0 {
            self.fps_ema += (1000.0 / ms - self.fps_ema) * 0.1;
        }
        let scale = match self.opts.budget_ms {
            Some(_) if ms > 0.0 => self.dynres.update(ms),
            Some(_) => self.dynres.scale,
            None => self.opts.render_scale,
        };
        // marks the session live: the game opens its (virtual) sound device
        self.game.frame_stats(self.fps_ema, ms, scale);
        let alpha = (self.acc / TICK) as f32;
        let frame = self.game.frame(alpha, self.t as f32);
        let mut overlays = self.game.overlays();
        self.image = self.renderer.render_play_image(&frame, &mut overlays, self.width, self.height, scale);
        &self.image
    }

    /// Take up to `out.len()` stereo frames of game sound (f32, -1..1) at
    /// [`Self::sample_rate`]. Call after [`Self::frame`]; returns frames written.
    pub fn audio(&mut self, out: &mut [[f32; 2]]) -> usize {
        self.game.inner.alive.audio.drain(out)
    }

    /// Sample rate of [`Self::audio`] (Hz).
    /// Where the last [`Self::frame`] spent its render time, one line:
    /// `encode_ms= wait_ms= copy_ms= (submit= prep= cull= falls= ocean= rest= hud=) rt= sv= up= draws= internal=WxH`
    /// (encode = CPU encode and submit, split by stage, wait = until the GPU finished the frame and the readback, copy =
    /// reading the mapped pixels).
    pub fn timing(&self) -> String {
        let s = self.renderer.last_play_stats;
        let (wait, copy) = self.renderer.last_readback_ms;
        let ([ocean, cull, falls, rest, submit, prep, hud], falls_on) = self.renderer.last_encode_ms;
        format!(
            "encode_ms={:.1} wait_ms={wait:.1} copy_ms={copy:.1} (submit={submit:.1} prep={prep:.1} cull={cull:.1} falls={falls:.1}{} ocean={ocean:.1} rest={rest:.1} hud={hud:.1}) rt={} sv={} up={} draws={} internal={}x{}",
            s.cpu_ms,
            if falls_on { "" } else { ",off" },
            self.renderer.water_rt_on() as u8,
            s.streamed_vertices,
            s.uploads,
            s.draws,
            s.internal.0,
            s.internal.1,
        )
    }

    /// Skip the pixel copy out of the readback buffer (still submit and wait):
    /// [`Self::frame`] then returns a black image.
    /// GPU time per pass of the last frame (`FP_GPU_TIMES=1`) and the
    /// triangles it drew: `gpu: skin= grass= shadow= ... total= tris main= shadow= near=`.
    pub fn gpu_times(&self) -> String {
        let [m, sh, ne] = self.renderer.last_tris;
        let t = self.renderer.last_gpu_times.as_deref().unwrap_or("(timestamps off: FP_GPU_TIMES=1)");
        format!("{t} tris main={m} shadow={sh} near={ne}")
    }

    pub fn set_skip_readback_copy(&mut self, skip: bool) {
        self.renderer.skip_readback_copy = skip;
    }

    /// One line on the GPU for a host's log: the features the
    /// device was made with, e.g. `ray_query=1` when the water is ray traced.
    pub fn gpu_summary(&self) -> String {
        let f = self.renderer.device.features();
        format!(
            "ray_query={} water_rt={}",
            f.contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY) as u8,
            (crate::water_rt::supported(&self.renderer.device) && crate::water_rt::wanted()) as u8
        )
    }

    pub fn sample_rate(&self) -> u32 {
        self.game.inner.alive.audio.sample_rate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds the whole island and renders on the GPU (llvmpipe works, about a
    /// minute): `cargo test -p foreplay-showcase --release host_session -- --ignored`.
    #[test]
    #[ignore = "builds the island and needs a GPU adapter"]
    fn host_session_plays_and_sounds() {
        let args: Vec<String> = ["--spawn", "plaza", "--width", "320", "--height", "180", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = match HostSession::new(&args) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("skipped: {e}");
                return;
            }
        };
        s.input().key(Key::W, true);
        let mut lit = 0;
        for _ in 0..3 {
            let img = s.frame(1.0 / 30.0);
            assert_eq!(img.dimensions(), (320, 180));
            lit = img.pixels().filter(|p| p.0[0] as u32 + p.0[1] as u32 + p.0[2] as u32 > 30).count();
        }
        assert!(lit > 320 * 180 / 4, "frame mostly black ({lit} lit pixels)");
        assert!((s.time() - 0.1).abs() < 0.01, "3 frames of 1/30 s = 12 ticks, t = {}", s.time());
        let mut buf = vec![[0.0f32; 2]; 4096];
        let n = s.audio(&mut buf);
        assert!(n > 0, "no sound queued");
        assert!(s.sample_rate() >= 8000);
    }
}
