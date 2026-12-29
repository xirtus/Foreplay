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
//! frame back, so a host only needs a pixel blit. With
//! [`HostSession::show_on_thread`] each picture goes out the moment it is done
//! and the loop never waits for it. Fewer copies (a shared swapchain image) can
//! come later without changing this API.

use super::app::{DynRes, InputState, TICK};
use super::game::IslandGame;
use super::Game;
use crate::launch::{island_game, play_scene, project_options, LaunchOptions, PluginGate};
use crate::draw_aside::{Drawer, Frame, Lent};
use crate::late_look::{LateLook, LateMouse, Taken};
use crate::show::{Picture, Shower};
use crate::render::Renderer;
use crate::scene::Scene;
use crate::steps::{self, Step};
use bevy_math::Vec2;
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
    renderer: Lent<Renderer>,
    /// Records a frame while the game works out the next, and that frame.
    drawer: Option<Drawer>,
    next: Option<Frame>,
    shower: Option<Arc<Shower>>,
    input: InputState,
    opts: LaunchOptions,
    dynres: DynRes,
    width: u32,
    height: u32,
    t: f64,
    acc: f64,
    fps_ema: f32,
    image: image::RgbaImage,
    /// Pointer position of the last motion the host passed on, see [`Self::late_pointer`].
    /// What the last frame's game steps, its people and things, and waiting for the frame before to
    /// be recorded took, ms.
    game_ms: [f32; 3],
    late_base: Option<Vec2>,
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
            None => LaunchOptions::default().with_args(&rest),
        };
        Self::with_options(opts)
    }

    /// Build from explicit options.
    pub fn with_options(opts: LaunchOptions) -> Result<Self, String> {
        if !crate::launch::LEVELS.contains(&opts.level.as_str()) {
            return Err(format!("unknown level {}", opts.level));
        }
        if opts.level.starts_with("kotor-") {
            return Err(format!("{} runs in its own window, not inside another program", opts.level));
        }
        crate::load_log::begin();
        let scene = Arc::new(play_scene(&opts.level));
        crate::load_log::note("[start] level built");
        let panel = opts.live_panel()?;
        let renderer = Renderer::new_with_graphics(&scene, panel.settings).map_err(|e| format!("renderer: {e:?}"))?;
        crate::load_log::note("[start] renderer ready");
        let mut game = island_game(scene.clone(), &opts);
        crate::load_log::note("[start] game ready");
        // the host plays the sound: never open the machine's output device
        game.inner.alive.audio.use_virtual();
        let mut renderer = renderer;
        renderer.live_ocean = true;
        renderer.prepare_overlays(&mut game.overlays());
        crate::load_log::note("[start] people, cars and train ready to draw");
        let mut input = InputState::new();
        input.panel = panel;
        let (width, height) = (opts.width.unwrap_or(1280), opts.height.unwrap_or(720));
        let dynres = DynRes::new(opts.budget_ms.unwrap_or(16.7), 0.5, opts.render_scale);
        Ok(Self {
            scene,
            game,
            renderer: Lent::new(renderer),
            drawer: None,
            next: None,
            shower: None,
            input,
            opts,
            dynres,
            width,
            height,
            t: 0.0,
            acc: 0.0,
            fps_ema: 60.0,
            image: image::RgbaImage::new(1, 1),
            late_base: None,
            game_ms: [0.0; 3],
        })
    }

    /// Keys, mouse buttons and mouse motion for the next ticks.
    pub fn input(&mut self) -> &mut InputState {
        &mut self.input
    }

    /// Turn on late look ([`crate::late_look`]): each frame is turned to the
    /// newest mouse sample as the last thing the GPU does on it. Returns the 4 KiB
    /// input page the host (or its driver) keeps writing, `None` where the GPU
    /// cannot read memory the CPU still writes. `FP_LATE_LOOK=0` keeps it off.
    ///
    /// Each picture is then handed out as soon as it is done instead of one frame
    /// later: the mouse in it would age by that whole frame (47.6 against 1.7 ms in
    /// Fernbank on an RTX 3070, at the same frame time). `FP_READBACK_SYNC=0` keeps
    /// the queued frame.
    pub fn late_look(&mut self) -> Option<*mut u8> {
        if std::env::var("FP_LATE_LOOK").is_ok_and(|v| v == "0") {
            return None;
        }
        if self.renderer.late_look.is_none() {
            self.renderer.late_look = LateLook::new(&self.renderer.device);
            if self.renderer.late_look.is_some() {
                self.renderer.pipelined_readback = std::env::var("FP_READBACK_SYNC").is_ok_and(|v| v == "0");
            }
        }
        self.renderer.late_look.as_ref().map(LateLook::page)
    }

    /// Pictures go to `show`, on a thread of its own, each as soon as the GPU is done with it, and
    /// [`Self::frame`] goes on without waiting ([`crate::show`]); what it returns is empty then.
    /// Dynamic resolution looks at the GPU's time from now on. `show` is not called any more once
    /// the session is dropped.
    ///
    /// Each [`Self::frame`] also records the frame before while the game works out this one
    /// ([`crate::draw_aside`]; `FP_SIDE_BY_SIDE=0`: one after the other), so the first call shows
    /// nothing yet. The player seen from behind, friends at their games and raiders then pose beside that too, a picture late (`FP_POSE_ASIDE=0`: not).
    ///
    /// # Errors
    /// When there is no thread to be had; nothing changes then.
    pub fn show_on_thread(&mut self, show: impl FnMut(Picture<'_>) + Send + 'static) -> std::io::Result<()> {
        let shower = Arc::new(Shower::start(self.renderer.device.clone(), show)?);
        if std::env::var("FP_SIDE_BY_SIDE").map_or(true, |v| v != "0") {
            let game = &mut self.game.inner;
            let aside = std::env::var("FP_POSE_ASIDE").map_or(true, |v| v != "0");
            game.alive.games.aside = aside;
            game.combat.pose_aside(aside);
            game.pose_aside = aside;
            game.rpg.aside = aside;
            if let Some(c) = &mut game.alive.crowd {
                c.aside = aside;
            }
            if let (Some(splats), Some(rain)) = (game.causal.painter(), game.alive.rain.painter()) {
                self.drawer = Some(Drawer::start(splats, rain)?);
            }
        }
        if let Some(waiting) = &mut self.next {
            waiting.show = shower.clone();
        }
        self.shower = Some(shower);
        self.image = image::RgbaImage::new(1, 1);
        Ok(())
    }

    /// The pointer position (window pixels) up to which the host has passed the
    /// motion on with [`InputState::mouse_motion`]; `None` while the pointer is
    /// away. Frames turn by what the page holds beyond it.
    pub fn late_pointer(&mut self, at: Option<(i16, i16)>) {
        self.late_base = at.map(|(x, y)| Vec2::new(x as f32, y as f32));
    }

    /// The picture [`Self::frame`] returned last.
    pub fn image(&self) -> &image::RgbaImage {
        &self.image
    }

    /// How many frames the returned picture is behind the one just encoded.
    pub fn frames_behind(&self) -> u32 {
        self.renderer.pipelined_readback as u32
    }

    /// What the frame [`Self::frame`] returned last took from the page.
    pub fn late_taken(&self) -> Option<Taken> {
        self.late_record(self.frames_behind())
    }

    /// The same for the frame encoded `behind` frames before the last one; `None`
    /// while the GPU has not reached its late look yet.
    pub fn late_record(&self, behind: u32) -> Option<Taken> {
        let l = self.renderer.late_look.as_ref()?;
        l.taken(l.frame().wrapping_sub(behind))
    }

    /// Whether the picture's late look was over before we began to wait for the picture.
    pub fn late_early(&self) -> bool {
        self.renderer.late_early
    }

    /// Whether the whole picture was complete by then.
    pub fn picture_early(&self) -> bool {
        self.renderer.readback_early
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
        let gpu = self.shower.as_ref().and_then(|s| s.gpu_ms());
        // The game's part, which leaves the renderer alone.
        let mut work = || {
            let mut ticks = 0;
            steps::at(Step::Game);
            let began = std::time::Instant::now();
            while self.acc >= TICK && ticks < MAX_TICKS {
                let input = self.input.take_tick();
                self.t += TICK;
                self.game.step_120hz(&input, self.t as f32);
                self.acc -= TICK;
                ticks += 1;
            }
            self.game_ms[0] = began.elapsed().as_secs_f32() * 1000.0;
            if ticks == MAX_TICKS {
                self.acc = self.acc.min(TICK);
            }
            let ms = dt as f32 * 1000.0;
            if ms > 0.0 {
                self.fps_ema += (1000.0 / ms - self.fps_ema) * 0.1;
            }
            let scale = match self.opts.budget_ms {
                Some(_) if ms > 0.0 => match gpu {
                    Some(gpu) => self.dynres.update_gpu(ms, gpu),
                    None => self.dynres.update(ms),
                },
                Some(_) => self.dynres.scale,
                None => self.opts.render_scale,
            };
            // marks the session live: the game opens its (virtual) sound device
            self.game.frame_stats(self.fps_ema, ms, scale);
            let alpha = (self.acc / TICK) as f32;
            steps::at(Step::Scene);
            let began = std::time::Instant::now();
            let mut frame = self.game.frame(alpha, self.t as f32);
            self.game_ms[1] = began.elapsed().as_secs_f32() * 1000.0;
            self.input.panel.draw(&mut frame);
            let mouse = self.late_base.map(|base| LateMouse { base, owed: self.input.pending_look(), sensitivity: self.input.sensitivity });
            (frame, scale, self.game.inner.late_view.zip(mouse), std::time::Instant::now())
        };
        let (frame, scale, late, ready) = match (&self.drawer, self.next.take()) {
            (Some(d), Some(before)) => d.draw(&mut self.renderer, before, work),
            _ => work(),
        };
        self.game_ms[2] = ready.elapsed().as_secs_f32() * 1000.0;
        let graphics = self.input.panel.settings;
        if let (Some(_), Some(show)) = (&self.drawer, &self.shower) {
            let game = &self.game.inner;
            self.next = Some(Frame {
                play: frame,
                splats: game.causal.splats_now(),
                rain: (game.alive.rain.env, game.alive.rain.segs.clone()),
                graphics,
                late,
                size: [self.width, self.height],
                scale,
                show: show.clone(),
            });
            steps::at(Step::Host);
            return &self.image;
        }
        self.renderer.set_graphics(graphics);
        if let Some(l) = &mut self.renderer.late_look {
            l.view = late;
        }
        let mut overlays = self.game.overlays();
        if let Some(to) = &self.shower {
            let given = self.renderer.render_play_shown(&frame, &mut overlays, self.width, self.height, scale, to);
            debug_assert!(given, "the thread that shows pictures is gone");
        } else {
            self.image = self.renderer.render_play_image(&frame, &mut overlays, self.width, self.height, scale);
        }
        steps::at(Step::Host);
        &self.image
    }

    /// Take up to `out.len()` stereo frames of game sound (f32, -1..1) at
    /// [`Self::sample_rate`]. Call after [`Self::frame`]; returns frames written.
    pub fn audio(&mut self, out: &mut [[f32; 2]]) -> usize {
        self.game.inner.alive.audio.drain(out)
    }

    /// Sample rate of [`Self::audio`] (Hz).
    /// Where the last [`Self::frame`] spent its render time, one line:
    /// `encode_ms= wait_ms= copy_ms= (submit= prep= cull= falls= ocean= rest= hud=) rt= sv=WHOLE+MOVED up= draws= internal=WxH`
    /// (encode = CPU encode and submit, split by stage, wait = until the GPU finished the frame and the readback, copy =
    /// reading the mapped pixels).
    pub fn timing(&self) -> String {
        let s = self.renderer.last_play_stats;
        let (wait, copy) = self.renderer.last_readback_ms;
        let ([ocean, cull, falls, rest, submit, prep, hud], falls_on) = self.renderer.last_encode_ms;
        format!(
            "ticks_ms={:.1} scene_ms={:.1} draw_wait_ms={:.1} encode_ms={:.1} wait_ms={wait:.1} copy_ms={copy:.1} (submit={submit:.1} prep={prep:.1} cull={cull:.1} falls={falls:.1}{} ocean={ocean:.1} rest={rest:.1} hud={hud:.1}) rt={} sv={}+{} up={} draws={} internal={}x{}",
            self.game_ms[0],
            self.game_ms[1],
            self.game_ms[2],
            s.cpu_ms,
            if falls_on { "" } else { ",off" },
            self.renderer.water_rt_on() as u8,
            s.streamed_vertices,
            s.moved_vertices,
            s.uploads,
            s.draws,
            s.internal.0,
            s.internal.1,
        )
    }

    /// The GPU memory in use and set aside (MiB), and the `most` labels that hold the largest part:
    /// `used= held= <label>=<MiB>x<count> ...`.
    pub fn gpu_memory(&self, most: usize) -> String {
        let Some(r) = self.renderer.device.generate_allocator_report() else { return "(no report)".into() };
        let mut by: std::collections::HashMap<&str, (u64, u32)> = std::collections::HashMap::new();
        for a in &r.allocations {
            let e = by.entry(&a.name).or_default();
            *e = (e.0 + a.size, e.1 + 1);
        }
        let mut by: Vec<_> = by.into_iter().collect();
        by.sort_by_key(|(name, (size, _))| (std::cmp::Reverse(*size), *name));
        let mib = |b: u64| b.div_ceil(1 << 20);
        let list: String = by.iter().take(most).map(|(n, (size, k))| format!(" {}={}x{k}", n.replace(' ', "_"), mib(*size))).collect();
        format!("used={} held={}{list}", mib(r.total_allocated_bytes), mib(r.total_reserved_bytes))
    }

    /// GPU time per pass of the last frame (`FP_GPU_TIMES=1`) and the
    /// triangles it drew: `gpu: skin= grass= shadow= ... total= tris main= shadow= near=`.
    pub fn gpu_times(&self) -> String {
        let [m, sh, ne] = self.renderer.last_tris;
        let t = self.renderer.last_gpu_times.as_deref().unwrap_or("(timestamps off: FP_GPU_TIMES=1)");
        format!("{t} tris main={m} shadow={sh} near={ne}")
    }

    /// Skip the pixel copy out of the readback buffer (still submit and wait):
    /// [`Self::frame`] then returns a black image.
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
            let img = s.frame(1.0 / 30.0).clone();
            assert_eq!(img.dimensions(), (320, 180));
            assert!(s.renderer.reads_ahead(), "no frame left under way: the next one would wait for itself");
            lit = img.pixels().filter(|p| p.0[0] as u32 + p.0[1] as u32 + p.0[2] as u32 > 30).count();
        }
        assert!(lit > 320 * 180 / 4, "frame mostly black ({lit} lit pixels)");
        assert!((s.time() - 0.1).abs() < 0.01, "3 frames of 1/30 s = 12 ticks, t = {}", s.time());
        let mut buf = vec![[0.0f32; 2]; 4096];
        let n = s.audio(&mut buf);
        assert!(n > 0, "no sound queued");
        assert!(s.sample_rate() >= 8000);
    }

    /// Passing over whole neighbourhoods changes the work, not the picture. Prints the time it takes
    /// both ways. `FP_AT` names another place, `FP_SHOTS=dir` keeps the pictures.
    /// `cargo test -p foreplay-showcase --release neighbourhoods_out -- --ignored --nocapture`.
    #[test]
    #[ignore = "builds the island and needs a Vulkan adapter"]
    fn neighbourhoods_out_of_sight_are_passed_over() {
        // SAFETY: run alone, before the session starts its threads.
        unsafe { std::env::set_var("FP_SHADOW_EVERY", "1") };
        let at = std::env::var("FP_AT").unwrap_or("harbor".into());
        let args: Vec<String> = ["--spawn", &at, "--width", "320", "--height", "180", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        for _ in 0..3 {
            s.frame(1.0 / 60.0);
        }
        let mut seen = Vec::new();
        for hoods in ["0", "1", "0", "1"] {
            // SAFETY: the renderer reads it on this thread.
            unsafe { std::env::set_var("FP_HOODS", hoods) };
            let mut culls = Vec::new();
            for _ in 0..5 {
                s.frame(0.0);
                culls.push(s.renderer.last_encode_ms.0[1]);
            }
            culls.sort_by(f32::total_cmp);
            println!("{at} FP_HOODS={hoods}: {:.2} ms, {:?} things; {}", culls[2], s.renderer.last_instances, crate::steps::spent(5));
            if let Some(d) = std::env::var_os("FP_SHOTS") {
                s.frame(0.0).save(Path::new(&d).join(format!("hoods-{at}-{}.png", seen.len()))).expect("save");
            }
            seen.push(s.renderer.last_instances);
        }
        assert!(seen[0].iter().all(|n| *n > 0) && seen.iter().all(|n| *n == seen[0]), "{at}: other things are drawn: {seen:?}");
    }

    /// A picture shown on the other thread is the one [`HostSession::frame`] returns, but for what
    /// differs between two of those anyway, with the newest mouse sample in it, and dynamic resolution hears how long the GPU took.
    /// `FP_SHOTS=dir` keeps the pictures.
    /// `cargo test -p foreplay-showcase --release shown_on_its_own_thread -- --ignored --nocapture`.
    #[test]
    #[ignore = "builds the island and needs a Vulkan adapter"]
    fn a_picture_shown_on_its_own_thread_is_the_same() {
        let args: Vec<String> = ["--spawn", "plaza", "--width", "330", "--height", "180", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        assert!(s.late_look().is_some(), "no shared memory");
        s.late_pointer(Some((100, 100)));
        s.renderer.late_look.as_ref().expect("on").put(140, 90, 7);
        for _ in 0..3 {
            s.frame(0.0);
        }
        let here: Vec<_> = (0..4).map(|_| s.frame(0.0).clone().into_raw()).collect();
        let far = |a: &[u8], b: &[u8]| {
            assert_eq!(a.len(), b.len());
            let off = || a.iter().zip(b).map(|(a, b)| a.abs_diff(*b));
            (off().filter(|d| *d > 0).count(), off().filter(|d| *d > 4).count())
        };
        let anyway = here[1..].iter().map(|p| far(p, &here[0])).fold((0, 0), |a, b| (a.0.max(b.0), a.1.max(b.1)));
        let (tx, rx) = std::sync::mpsc::channel();
        s.show_on_thread(move |p| {
            let rows: Vec<u8> = p.pixels.chunks(p.stride).take(p.height).flat_map(|r| &r[..p.width * 4]).copied().collect();
            tx.send((p.number, p.taken.map(|t| (t.seq, t.tsc)), rows)).expect("the test waits");
        }).expect("a thread");
        for _ in 0..3 {
            s.frame(0.0);
        }
        // the last one is only recorded with the next
        s.frame(0.0);
        println!("{} gpu={:?}", s.timing(), s.shower.as_ref().and_then(|s| s.gpu_ms()));
        // another place for the pictures: the one still waiting goes there already
        let (tx, other) = std::sync::mpsc::channel();
        s.show_on_thread(move |p| tx.send(p.number).expect("the test waits")).expect("a thread");
        s.frame(0.0);
        drop(s);
        assert_eq!(other.iter().collect::<Vec<_>>().len(), 1);
        let there: Vec<_> = rx.iter().collect();
        assert_eq!(there.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(), [1, 2, 3].map(|n| (n, Some((1, 7)))));
        if let Some(dir) = std::env::var_os("FP_SHOTS") {
            for (n, p) in here.iter().chain(there.iter().map(|p| &p.2)).enumerate() {
                let img = image::RgbaImage::from_raw(330, 180, p.clone()).expect("the size asked for");
                img.save(std::path::Path::new(&dir).join(format!("shown-{n}.png"))).expect("a picture");
            }
        }
        for (n, _, p) in &there {
            let off = here.iter().map(|h| far(p, h)).min().expect("some");
            println!("picture {n}: {off:?} values differ and differ by more than 4, {anyway:?} between two others");
            // turned this far, a pixel on somebody's outline falls to either side of it now and then
            assert!(off.0 <= anyway.0 * 2 && off.1 <= anyway.1 + 3 * 2, "picture {n}");
        }
    }

    /// Which moving things take the graphics memory where `FP_AT` (default: plaza) starts the player,
    /// the heaviest first: how much, how often drawn, how far away, how large, twins of the same
    /// shape, and what they are made of.
    /// `cargo test -p foreplay-showcase --release what_moving_things_weigh -- --ignored --nocapture`.
    #[test]
    #[ignore = "prints numbers, builds the island and needs a Vulkan adapter"]
    fn what_moving_things_weigh() {
        use std::collections::HashMap;
        let at = std::env::var("FP_AT").unwrap_or_else(|_| "plaza".into());
        let args: Vec<String> = ["--spawn", &at, "--width", "330", "--height", "180", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        for _ in 0..12 {
            s.frame(1.0 / 60.0);
        }
        let eye = s.game.inner.alive.eye;
        let mut twins: HashMap<(usize, usize, u64), u32> = HashMap::new();
        let mut list: Vec<_> = s.renderer.kept_meshes().into_iter().map(|(m, places)| {
            let bytes = std::mem::size_of_val(&m.vertices[..]) + std::mem::size_of_val(&m.indices[..]);
            let shape = m.vertices.iter().fold(0u64, |h, v| v.pos.iter().fold(h, |h, x| h.rotate_left(5).wrapping_mul(0x517c_c1b7_2722_0a95) ^ u64::from(x.to_bits())));
            let key = (m.vertices.len(), m.indices.len(), shape);
            *twins.entry(key).or_default() += 1;
            (bytes, m, places, key)
        }).collect();
        list.sort_by_key(|e| std::cmp::Reverse(e.0));
        println!("{at}: {} meshes, {} MB", list.len(), list.iter().map(|e| e.0).sum::<usize>() >> 20);
        for (bytes, m, places, key) in &list {
            let (lo, hi) = m.bounds();
            let mut mats: HashMap<u32, usize> = HashMap::new();
            m.vertices.iter().for_each(|v| *mats.entry(v.mat).or_default() += 1);
            let mut mats: Vec<_> = mats.into_iter().collect();
            mats.sort_by_key(|(k, n)| (std::cmp::Reverse(*n), *k));
            let far = places.iter().map(|p| p.distance(eye)).fold(f32::INFINITY, f32::min);
            println!("  {:6} KB {:7} tri x{} {far:5.0} m size {:?} twins {} mats {:?}", bytes >> 10, m.indices.len() / 3, places.len(), ((hi - lo) * 100.0).round() / 100.0, twins[key], &mats[..mats.len().min(5)]);
        }
    }

    /// What the graphics memory is filled with, where `FP_AT` (default: plaza) starts the player.
    /// `cargo test -p foreplay-showcase --release fills_the_graphics_memory -- --ignored --nocapture`.
    #[test]
    #[ignore = "prints numbers, builds the island and needs a Vulkan adapter"]
    fn what_fills_the_graphics_memory() {
        let at = std::env::var("FP_AT").unwrap_or_else(|_| "plaza".into());
        let args: Vec<String> = ["--spawn", &at, "--width", "330", "--height", "180", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        println!("at the start: {}", s.gpu_memory(0));
        for _ in 0..12 {
            s.frame(1.0 / 60.0);
        }
        println!("{at}: {}", s.gpu_memory(80).replace(' ', "\n  "));
    }

    /// People sent as places and normals only give the same picture as sent whole, and nearly all of
    /// them are. `FP_SHOTS=dir` keeps the pictures.
    /// `cargo test -p foreplay-showcase --release moved_people -- --ignored --nocapture`.
    #[test]
    #[ignore = "builds the island and needs a Vulkan adapter"]
    fn moved_people_look_the_same() {
        let args: Vec<String> = ["--spawn", "plaza", "--width", "330", "--height", "180", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        // whoever changes to another step of detail is sent whole twice
        let mut settled = false;
        for _ in 0..10 {
            s.frame(1.0 / 60.0);
            let p = s.renderer.last_play_stats;
            println!("whole {} moved {}", p.streamed_vertices, p.moved_vertices);
            settled = p.moved_vertices > p.streamed_vertices * 5;
        }
        assert!(settled);
        let mut shots = Vec::new();
        for on in [true, false, true] {
            s.renderer.move_on_gpu(on);
            for _ in 0..3 {
                s.frame(0.0);
            }
            let img = s.frame(0.0).clone();
            if let Some(dir) = std::env::var_os("FP_SHOTS") {
                img.save(std::path::Path::new(&dir).join(format!("moved-{}-{on}.png", shots.len()))).expect("a picture");
            }
            shots.push(img.into_raw());
        }
        let far = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a.abs_diff(**b) > 2).count();
        let (other, anyway) = (far(&shots[0], &shots[1]), far(&shots[0], &shots[2]));
        println!("{other} values differ, {anyway} between two others");
        assert!(other <= anyway * 2 + shots[0].len() / 500, "{other} {anyway}");
    }

    /// Far people and things with fewer triangles give the same picture as whole ones.
    /// `FP_SHOTS=dir` keeps the pictures, `FP_AT` is another place than the harbour.
    /// `cargo test -p foreplay-showcase --release far_things -- --ignored --nocapture`.
    #[test]
    #[ignore = "builds the island and needs a Vulkan adapter"]
    fn far_things_look_the_same() {
        let at = std::env::var("FP_AT").unwrap_or_else(|_| "harbor".into());
        let args: Vec<String> = ["--spawn", &at, "--width", "330", "--height", "180", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        for _ in 0..8 {
            s.frame(1.0 / 60.0);
        }
        // the lists come from a thread of their own, for what is drawn now; the island goes on
        // loading meanwhile, so few frames keep this within 15 GB
        for _ in 0..3 {
            s.frame(0.0);
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
        let mut shots = Vec::new();
        let mut tris = Vec::new();
        for on in [true, false, true] {
            s.renderer.far = on;
            for _ in 0..2 {
                s.frame(0.0);
            }
            let img = s.frame(0.0).clone();
            tris.push(s.renderer.far_tris());
            if let Some(dir) = std::env::var_os("FP_SHOTS") {
                img.save(std::path::Path::new(&dir).join(format!("far-{at}-{}-{on}.png", shots.len()))).expect("a picture");
            }
            shots.push(img.into_raw());
        }
        let off = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(a, b)| a.abs_diff(**b) > 24).count() as f32 / a.len() as f32;
        let (other, anyway) = (off(&shots[0], &shots[1]), off(&shots[0], &shots[2]));
        println!("{at}: {} triangles that move, whole {}; {other:.5} of the picture differs, {anyway:.5} between two others", tris[0], tris[1]);
        assert!(tris[0] * 2 < tris[1] && other <= anyway + 0.002, "{tris:?} {other} {anyway}");
    }

    /// The GPU draws while the CPU prepares the next frame: after a long pause the frame before is
    /// done and nothing waits. `cargo test -p foreplay-showcase --release after_a_pause -- --ignored --nocapture`.
    #[test]
    #[ignore = "builds the island and needs a GPU adapter"]
    fn after_a_pause_the_frame_before_is_ready() {
        let args: Vec<String> = ["--spawn", "plaza", "--width", "320", "--height", "180", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        s.renderer.pipelined_readback = true;
        for _ in 0..4 {
            s.frame(1.0 / 60.0);
        }
        println!("no pause: {}", s.timing());
        // far longer than a frame takes, also on llvmpipe
        std::thread::sleep(std::time::Duration::from_secs(20));
        s.frame(1.0 / 60.0);
        println!("20 s pause: {}", s.timing());
        assert!(s.renderer.readback_early, "waited for a frame that had 20 s to finish");
    }

    /// Skipping hidden things changes the work, not the picture. Prints the GPU time of
    /// each part both ways. `FP_SHOTS=dir` keeps the pictures.
    /// `cargo test -p foreplay-showcase --release hidden_things -- --ignored --nocapture`.
    #[test]
    #[ignore = "builds the island and needs a Vulkan adapter"]
    fn hidden_things_are_not_shaded() {
        // SAFETY: run alone, before the session starts its threads.
        unsafe { std::env::set_var("FP_GPU_TIMES", "1") };
        let args: Vec<String> = ["--spawn", "plaza", "--width", "640", "--height", "360", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        for _ in 0..3 {
            s.frame(1.0 / 60.0);
        }
        let mut shots = Vec::new();
        for (hidden, cutouts) in [("1", "0"), ("0", "0"), ("0", "1")] {
            // SAFETY: the renderer reads them on this thread.
            unsafe {
                std::env::set_var("FP_SHADE_HIDDEN", hidden);
                std::env::set_var("FP_CUTOUT_Z", cutouts);
            }
            for _ in 0..5 {
                s.frame(0.0);
            }
            shots.push(s.frame(0.0).clone());
            println!("FP_SHADE_HIDDEN={hidden} FP_CUTOUT_Z={cutouts}: {}", s.renderer.last_gpu_times.as_deref().unwrap_or("no timestamps"));
            if let Some(d) = std::env::var_os("FP_SHOTS") {
                shots.last().expect("shot").save(Path::new(&d).join(format!("hidden{hidden}{cutouts}.png"))).expect("save");
            }
        }
        for shot in &shots[1..] {
            let far = shots[0].pixels().zip(shot.pixels()).filter(|(a, b)| a.0.iter().zip(b.0).any(|(a, b)| a.abs_diff(b) > 8)).count();
            println!("{far} of {} pixels differ", 640 * 360);
            assert!(far < 640 * 360 / 200, "{far} pixels differ");
        }
    }

    /// At another picture size the falls keep their spray: it is set up once, and looks like one that
    /// is set up anew. `cargo test -p foreplay-showcase --release falls_keep -- --ignored --nocapture`.
    #[test]
    #[ignore = "builds the island and needs a Vulkan adapter"]
    fn the_falls_keep_their_spray_at_another_size() {
        let args: Vec<String> = ["--spawn", "falls", "--width", "640", "--height", "360", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        let set_up = || crate::load_log::take().iter().filter(|l| l.contains("falls fx prepare")).count();
        for _ in 0..4 {
            s.frame(1.0 / 60.0);
        }
        assert_eq!(set_up(), 1, "the falls are not in the picture");
        s.opts.render_scale = 0.75;
        for _ in 0..4 {
            s.frame(0.0);
        }
        let kept = s.frame(0.0).clone();
        assert_eq!(set_up(), 0, "set up again at another size");
        // SAFETY: the renderer reads it on this thread.
        unsafe { std::env::set_var("FP_FALLS_REBUILD", "1") };
        for _ in 0..4 {
            s.frame(0.0);
        }
        let anew = s.frame(0.0).clone();
        assert!(set_up() > 0);
        if let Some(d) = std::env::var_os("FP_SHOTS") {
            kept.save(Path::new(&d).join("falls_kept.png")).expect("save");
            anew.save(Path::new(&d).join("falls_anew.png")).expect("save");
        }
        let far = kept.pixels().zip(anew.pixels()).filter(|(a, b)| a.0.iter().zip(b.0).any(|(a, b)| a.abs_diff(b) > 40)).count();
        println!("{far} of {} pixels differ", 640 * 360);
        assert!(far < 640 * 360 / 50, "{far} pixels differ");
    }

    /// A frame turned by late look is much closer to the frame the turned camera
    /// draws than to the one it started from. `FP_SHOTS=dir` keeps the pictures.
    /// `cargo test -p foreplay-showcase --release late_look_turns -- --ignored`.
    #[test]
    #[ignore = "builds the island and needs a Vulkan adapter"]
    fn late_look_turns_the_island() {
        let args: Vec<String> = ["--spawn", "plaza", "--width", "640", "--height", "360", "--fixed-res"].iter().map(|s| s.to_string()).collect();
        let mut s = HostSession::new(&args).expect("session");
        assert!(s.late_look().is_some(), "no shared memory");
        s.late_pointer(Some((100, 100)));
        let put = |s: &HostSession, x: i16, y: i16| s.renderer.late_look.as_ref().expect("on").put(x, y, 7);
        put(&s, 100, 100);
        for _ in 0..3 {
            s.frame(1.0 / 60.0);
        }
        let before = s.frame(0.0).clone();
        put(&s, 140, 90);
        let late = s.frame(0.0).clone();
        let took = s.late_taken().expect("record");
        s.input().mouse_motion(40.0, -10.0);
        s.late_pointer(Some((140, 90)));
        s.frame(super::TICK * 1.01);
        let truth = s.frame(0.0).clone();
        if let Some(d) = std::env::var_os("FP_SHOTS") {
            for (n, i) in [("before", &before), ("late", &late), ("truth", &truth)] {
                i.save(Path::new(&d).join(format!("{n}.png"))).expect("save");
            }
        }
        let diff = |a: &image::RgbaImage, b: &image::RgbaImage| a.as_raw().iter().zip(b.as_raw()).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / a.as_raw().len() as f64;
        let (moved, left) = (diff(&before, &truth), diff(&late, &truth));
        println!("mean difference from the turned camera's frame: before={moved:.2} late={left:.2}");
        assert!((took.motion.x - 40.0 * 0.0022).abs() < 1e-5 && took.tsc == 7);
        assert!(left < moved * 0.5, "before={moved:.2} late={left:.2}");
    }
}
