//! The window: keys and mouse, the pace of the frames, and how fine a picture this machine draws in time.
use super::panels::{self, Ask, Desk, Menu, Painter, Times};
use super::{Failure, Options, device, sound::Speaker};
use foreplay_sand::play::{Beach, Camera, Input, Mode, Tool, game::Phase};
use foreplay_sand::render::{Look, Renderer};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

pub fn run(o: Options) -> Result<(), Failure> {
    let el = EventLoop::new()?;
    let mut app = App {
        o,
        run: None,
        failed: None,
    };
    el.run_app(&mut app)?;
    app.failed.map_or(Ok(()), Err)
}

/// Milliseconds a picture may take when the machine is timed at the start.
const LIMIT: f32 = 8.0;
/// Pictures between two looks at how things go.
const SPAN: usize = 120;

/// Even steps out of uneven arrivals. A picture that comes 15 ms after the last and one that comes 18 ms
/// after it are both shown for one refresh of the screen, so the beach moves on by that much for each.
#[derive(Debug, Default)]
struct Steps {
    refresh: f32,
    last: Vec<f32>,
    owed: f32,
    steady: bool,
}
impl Steps {
    fn next(&mut self, dt: f32) -> f32 {
        if self.refresh <= 0.0 || dt > 0.1 {
            self.owed = 0.0;
            return dt;
        }
        self.last.push(dt);
        if self.last.len() == 45 {
            let m = pick(&mut self.last, 0.5);
            let n = (m / self.refresh).round();
            self.steady = n >= 1.0 && (m / (n * self.refresh) - 1.0).abs() < 0.08;
            self.last.clear();
        }
        if !self.steady {
            self.owed = 0.0;
            return dt;
        }
        self.owed += dt;
        let step = (self.owed / self.refresh).round().max(1.0) * self.refresh;
        // never more than one refresh ahead of the clock
        self.owed = (self.owed - step).max(-self.refresh);
        step
    }
}
fn pick(a: &mut [f32], k: f32) -> f32 {
    a.sort_by(f32::total_cmp);
    a.get((a.len() as f32 * k) as usize).copied().unwrap_or(0.0)
}

/// Decides when the picture must get lighter, or may get finer.
#[derive(Debug, Default)]
struct Judge {
    all: Vec<f32>,
    late: u32,
    rest: u32,
    top: usize,
    /// draw every second refresh, so that a fast screen gets an even 60 and not a mix
    half: bool,
    seen: u32,
}
impl Judge {
    /// Nothing before this moment says anything about what comes.
    fn cut(&mut self) {
        self.all.clear();
        (self.late, self.rest) = (0, 1);
    }
    /// One more picture, `dt` seconds after the last. Answers with the look to change to.
    fn next(
        &mut self,
        dt: f32,
        refresh: f32,
        sand: f32,
        card: f32,
        look: usize,
        auto: bool,
    ) -> Option<usize> {
        self.seen += 1;
        self.all.push(dt);
        if self.all.len() < SPAN {
            return None;
        }
        let mid = pick(&mut self.all, 0.5);
        let slow = pick(&mut self.all, 0.9);
        self.all.clear();
        if self.rest > 0 {
            self.rest -= 1;
            self.late = 0;
            return None;
        }
        if !self.half && refresh > 0.0 && refresh < 0.0105 && slow > refresh * 1.6 {
            (self.half, self.rest) = (true, 1);
            return None;
        }
        let goal = (refresh * if self.half { 2.0 } else { 1.0 }).max(1.0 / 61.0);
        self.late = if mid > goal * 1.3 { self.late + 1 } else { 0 };
        let not_the_picture = sand > mid * 600.0 || (card > 0.0 && card < goal * 600.0);
        if !auto || self.late < 2 || not_the_picture || look == 0 {
            return None;
        }
        self.top = look - 1;
        (self.late, self.rest) = (0, 2);
        Some(self.top)
    }
    /// Between two scenes, where nobody sees it change.
    fn finer(&mut self, refresh: f32, card: f32, look: usize, auto: bool) -> Option<usize> {
        let goal = (refresh * if self.half { 2.0 } else { 1.0 }).max(1.0 / 61.0);
        let easy = card > 0.0 && card < goal * 360.0;
        (auto && easy && self.seen > 600 && look < self.top).then(|| {
            self.seen = 0;
            look + 1
        })
    }
}

/// The window itself, and everything on its way to it.
struct Glass {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    format: wgpu::TextureFormat,
    dev: wgpu::Device,
    queue: wgpu::Queue,
    paint: Painter,
    events: Vec<egui::Event>,
    mouse: egui::Pos2,
    points: f32,
    began: Instant,
}
impl Glass {
    fn new(el: &ActiveEventLoop, o: &Options) -> Result<Glass, Failure> {
        let size: winit::dpi::Size = match o.size {
            Some(s) => winit::dpi::PhysicalSize::<u32>::from(s).into(),
            None => winit::dpi::LogicalSize::new(1280, 720).into(),
        };
        let a = Window::default_attributes()
            .with_title("Shoreline")
            .with_min_inner_size(winit::dpi::LogicalSize::new(960, 600));
        let window = Arc::new(el.create_window(a.with_inner_size(size))?);
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let (adapter, dev, queue) = device(&instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("this display cannot show the picture")?;
        // the picture is finished with its own curve, so it goes out as it is
        let format = config.format.remove_srgb_suffix();
        config.view_formats = vec![format];
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&dev, &config);
        println!("{}", adapter.get_info().name);
        Ok(Glass {
            points: window.scale_factor() as f32,
            window,
            surface,
            config,
            format,
            paint: Painter::new(&dev, format),
            dev,
            queue,
            events: vec![],
            mouse: egui::Pos2::ZERO,
            began: Instant::now(),
        })
    }
    fn next(&self) -> Option<(wgpu::SurfaceTexture, wgpu::TextureView)> {
        use wgpu::CurrentSurfaceTexture as C;
        let t = match self.surface.get_current_texture() {
            C::Success(t) | C::Suboptimal(t) => t,
            C::Outdated | C::Lost => {
                self.surface.configure(&self.dev, &self.config);
                return None;
            }
            _ => return None,
        };
        let v = t.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.format),
            ..Default::default()
        });
        Some((t, v))
    }
    fn panels(&mut self, view: &wgpu::TextureView, clear: bool, f: impl FnMut(&egui::Context)) {
        let input = egui::RawInput {
            time: Some(self.began.elapsed().as_secs_f64()),
            events: std::mem::take(&mut self.events),
            ..Default::default()
        };
        let size = (self.config.width, self.config.height);
        self.paint.paint(
            &self.dev,
            &self.queue,
            view,
            size,
            self.points,
            input,
            clear,
            f,
        );
    }
    /// How large to draw at this look: never more than the window has.
    fn size(&self, l: Look) -> (u32, u32) {
        let k = (l.scale / self.points).min(1.0);
        let s = |x: u32| ((x as f32 * k).round() as u32).max(8);
        (s(self.config.width), s(self.config.height))
    }
    fn refresh(&self) -> f32 {
        self.window
            .current_monitor()
            .and_then(|m| m.refresh_rate_millihertz())
            .map_or(0.0, |r| 1000.0 / r as f32)
    }
}

/// The beach, once it is made.
struct Shoreline {
    beach: Beach,
    r: Renderer,
    desk: Desk,
    speaker: Option<Speaker>,
    /// you chose silence yourself
    hushed: bool,
    input: Input,
    /// forwards, back, left, right
    keys: [bool; 4],
    grabbed: bool,
    last: Instant,
    act: usize,
    steps: Steps,
    judge: Judge,
    /// the finest look that this machine drew in time when it was timed
    best: usize,
    times: Times,
    worst: (f32, Instant),
    typical: Vec<f32>,
    /// what the graphics card took for the last picture, in tenths of a millisecond
    card: Arc<AtomicU32>,
    refresh: f32,
}
impl Shoreline {
    fn new(g: &Glass, o: &Options) -> Shoreline {
        let mut beach = Beach::new();
        let start = o
            .look
            .and_then(|l| Look::ALL.iter().position(|a| *a == l))
            .unwrap_or(2);
        let look = Look::ALL[start];
        let (dev, queue) = (g.dev.clone(), g.queue.clone());
        let mut r = Renderer::new(dev, queue, g.format, look, &mut beach.play_mut().st.s);
        beach.watch(o.scene.unwrap_or(0));
        for _ in 0..4 {
            beach.frame(1.0 / 60.0, &Input::default());
        }
        let mut times = Times::default();
        let best = if o.look.is_some() {
            start
        } else {
            let (l, ms) = fit(g, &mut r, &mut beach);
            times.start = ms;
            l
        };
        r.set_look(Look::ALL[best]);
        let refresh = g.refresh();
        let mut s = Shoreline {
            r,
            desk: Desk {
                auto: o.look.is_none(),
                look: best,
                ..Default::default()
            },
            speaker: None,
            hushed: o.quiet,
            input: Input::default(),
            keys: [false; 4],
            grabbed: false,
            last: Instant::now(),
            act: beach.act,
            beach,
            steps: Steps {
                refresh,
                ..Default::default()
            },
            judge: Judge {
                top: (best + 1).min(finest(g)),
                rest: 1,
                ..Default::default()
            },
            best,
            times,
            worst: (0.0, Instant::now()),
            typical: vec![],
            card: Default::default(),
            refresh,
        };
        if o.play {
            s.beach.begin(o.game);
        }
        s
    }
    fn look(&mut self, l: usize) {
        if l != self.desk.look {
            self.desk.look = l;
            self.r.set_look(Look::ALL[l]);
        }
    }
    fn playing(&self) -> bool {
        self.beach.play().mode == Mode::Play
    }
    fn grab(&mut self, g: &Glass, on: bool) {
        self.grabbed = on;
        let w = &g.window;
        let _ = if on {
            w.set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| w.set_cursor_grab(CursorGrabMode::Confined))
        } else {
            w.set_cursor_grab(CursorGrabMode::None)
        };
        w.set_cursor_visible(!on);
        if !on {
            (self.input, self.keys) = Default::default();
        }
    }
    fn sound(&mut self, on: bool) {
        if on && self.speaker.is_none() {
            self.speaker = Speaker::new();
        }
        if let Some(s) = &mut self.speaker {
            s.set(on);
        }
        self.desk.sound = on && self.speaker.is_some();
    }
    fn open(&mut self, g: &Glass, m: Menu) {
        self.desk.menu = Some(m);
        self.grab(g, false);
    }
    fn cut(&mut self) {
        self.judge.cut();
        let card = self.card.load(Relaxed) as f32 / 10.0;
        let d = &self.desk;
        if let Some(l) = self.judge.finer(self.refresh, card, d.look, d.auto) {
            self.look(l);
        }
    }
    fn carry_out(&mut self, g: &Glass, a: Ask) {
        let d = &mut self.desk;
        match a {
            Ask::Watch(i) => {
                (d.menu, d.paused) = (None, false);
                self.beach.watch(i);
                self.cut();
            }
            Ask::Begin(game) => {
                (d.menu, d.paused, d.slow, d.settings) = (None, false, false, false);
                self.beach.begin(game);
                if !self.hushed && !d.sound {
                    self.sound(true);
                }
                self.cut();
                self.grab(g, true);
            }
            Ask::Menu => {
                let m = if self.playing() {
                    Menu::Paused
                } else {
                    Menu::Start
                };
                self.open(g, m);
            }
            Ask::Back => {
                d.menu = None;
                self.grab(g, true);
            }
            Ask::Stay => {
                d.menu = None;
                self.beach.play_mut().game_stop();
                self.grab(g, true);
            }
            Ask::Hold(t) => self.beach.play_mut().set_tool(t),
            Ask::Ready => self.beach.play_mut().ready(),
            Ask::Light(h) => self.beach.play_mut().set_light(h),
            Ask::From(c) => self.beach.play_mut().camera = c,
            Ask::View(n) => self.beach.play_mut().st.c.view = n,
            Ask::Tide(t) => self.beach.play_mut().set_tide(t),
            Ask::Waves(s) => self.beach.play_mut().set_surf(s),
            Ask::Quality(q) => {
                d.auto = q.is_none();
                let l = q.unwrap_or(self.best.min(self.judge.top));
                self.look(l);
                self.judge.cut();
            }
            Ask::Sound => {
                let on = !d.sound;
                self.hushed = !on;
                self.sound(on);
            }
            Ask::Pause => d.paused = !d.paused,
            Ask::Half => d.slow = !d.slow,
            Ask::Settings => {
                d.settings = !d.settings;
                if d.settings {
                    self.grab(g, false);
                }
            }
            Ask::Times => d.times = !d.times,
        }
    }
    fn frame(&mut self, g: &mut Glass) {
        // waiting for the screen comes first, so that the time between two frames is the time they show
        let Some((out, view)) = g.next() else { return };
        let real = self.last.elapsed().as_secs_f32();
        self.last = Instant::now();
        let dt = self.steps.next(real);
        let k = |a: usize, b: usize| self.keys[a] as i32 as f32 - self.keys[b] as i32 as f32;
        self.input.walk = [k(0, 1), k(3, 2)];
        {
            let d = &mut self.desk;
            let mut p = self.beach.play_mut();
            p.paused = d.paused || d.menu.is_some();
            p.rate = if d.slow { 0.5 } else { 1.0 };
            d.update(&mut p, dt);
        }
        let t0 = Instant::now();
        self.beach.frame(dt, &self.input);
        let i = &mut self.input;
        (i.jump, i.pack, i.put, i.arch) = (false, false, false, false);
        let sand = t0.elapsed().as_secs_f32() * 1e3;
        if let Some(s) = &mut self.speaker {
            let p = self.beach.play();
            if !p.paused {
                s.hear(&p.st.snd, dt);
            }
        }
        if self.act != self.beach.act {
            self.act = self.beach.act;
            self.cut();
        }
        if self.beach.play().game.over && self.desk.menu.is_none() {
            self.open(g, Menu::Over);
        }
        let t0 = Instant::now();
        let size = g.size(Look::ALL[self.desk.look]);
        {
            let p = &mut *self.beach.play_mut();
            self.r
                .render(&mut p.st.s, &mut p.st.c, &view, size.0, size.1);
        }
        let (d, beach, times) = (&self.desk, &self.beach, &self.times);
        let mut asks = vec![];
        g.panels(&view, false, |ctx| {
            asks.extend(panels::show(ctx, d, &beach.play(), beach.act, times));
        });
        let (card, sent) = (self.card.clone(), Instant::now());
        g.queue.on_submitted_work_done(move || {
            card.store((sent.elapsed().as_secs_f32() * 1e4) as u32, Relaxed);
        });
        g.queue.present(out);
        self.read(real * 1e3, sand, t0.elapsed().as_secs_f32() * 1e3, size);
        for a in asks {
            self.carry_out(g, a);
        }
        let (d, t) = (&self.desk, &self.times);
        if d.menu.is_none()
            && !d.paused
            && let Some(l) = self
                .judge
                .next(real, self.refresh, t.sand, t.card, d.look, d.auto)
        {
            self.look(l);
        }
    }
    fn read(&mut self, real: f32, sand: f32, picture: f32, size: (u32, u32)) {
        let t = &mut self.times;
        let ease = |a: &mut f32, b: f32| *a += (b - *a) * 0.08;
        ease(&mut t.sand, sand);
        ease(&mut t.picture, picture);
        ease(&mut t.card, self.card.load(Relaxed) as f32 / 10.0);
        t.size = size;
        self.typical.push(real);
        if self.typical.len() >= 60 {
            t.typical = pick(&mut self.typical, 0.5);
            self.typical.clear();
        }
        if real > self.worst.0 || self.worst.1.elapsed().as_secs_f32() > 5.0 {
            self.worst = (real, Instant::now());
        }
        t.worst = self.worst.0;
    }
    fn key(&mut self, g: &Glass, k: KeyCode, down: bool, again: bool) {
        use KeyCode as K;
        let playing = self.playing();
        if down && !again {
            let ask = match k {
                K::KeyM => Some(Ask::Sound),
                K::KeyC => Some(Ask::View((self.beach.play().st.c.view + 1) % 3)),
                K::KeyI => Some(Ask::Times),
                K::KeyT => Some(Ask::Half),
                K::KeyP => Some(Ask::Pause),
                K::Tab => Some(Ask::Settings),
                _ => None,
            };
            if let Some(a) = ask {
                return self.carry_out(g, a);
            }
        }
        if let Some(m) = self.desk.menu {
            if down && !again {
                match k {
                    K::Enter => self.carry_out(g, panels::choices(m)[0].1),
                    K::Escape if m == Menu::Paused => self.carry_out(g, Ask::Back),
                    K::Escape if m == Menu::Start => self.desk.menu = None,
                    _ => {}
                }
            }
            return;
        }
        if !playing {
            if down && !again && k == K::Escape {
                self.desk.settings = false;
            }
            return;
        }
        let i = &mut self.input;
        match k {
            K::KeyW | K::ArrowUp => self.keys[0] = down,
            K::KeyS | K::ArrowDown => self.keys[1] = down,
            K::KeyA | K::ArrowLeft => self.keys[2] = down,
            K::KeyD | K::ArrowRight => self.keys[3] = down,
            K::ShiftLeft | K::ShiftRight => i.run = down,
            K::KeyQ => i.crouch = down,
            K::KeyR => i.scoop = down,
            K::KeyE => i.fire = down,
            K::KeyG => i.smooth = down,
            _ if !down || again => {}
            K::Space => i.jump = true,
            K::KeyF => i.pack = true,
            K::KeyN => i.put = true,
            K::KeyB => i.arch = true,
            K::Escape => self.open(g, Menu::Paused),
            K::Enter if self.beach.play().game.phase == Phase::Build => {
                self.carry_out(g, Ask::Ready);
            }
            K::KeyV => {
                let next = match self.beach.play().camera {
                    Camera::First => Camera::Third,
                    Camera::Third => Camera::Orbit,
                    Camera::Orbit => Camera::Film,
                    Camera::Film => Camera::First,
                };
                self.carry_out(g, Ask::From(next));
            }
            K::Digit1 => self.carry_out(g, Ask::Hold(Tool::Hands)),
            K::Digit2 => self.carry_out(g, Ask::Hold(Tool::Spade)),
            K::Digit3 => self.carry_out(g, Ask::Hold(Tool::Bucket)),
            K::Digit4 => self.carry_out(g, Ask::Hold(Tool::Drip)),
            K::Digit5 => self.carry_out(g, Ask::Hold(Tool::Roller)),
            K::Digit6 => self.carry_out(g, Ask::Hold(Tool::Shovel)),
            K::Digit7 => self.carry_out(g, Ask::Hold(Tool::Fort)),
            _ => {}
        }
    }
    fn button(&mut self, g: &mut Glass, b: MouseButton, down: bool) {
        let used =
            self.desk.menu.is_some() || !self.playing() || g.paint.ctx.is_pointer_over_egui();
        if self.grabbed {
            match b {
                MouseButton::Right => self.input.scoop = down,
                MouseButton::Left => self.input.fire = down,
                _ => {}
            }
        } else if used || !down {
            let button = match b {
                MouseButton::Left => egui::PointerButton::Primary,
                MouseButton::Right => egui::PointerButton::Secondary,
                _ => return,
            };
            g.events.push(egui::Event::PointerButton {
                pos: g.mouse,
                button,
                pressed: down,
                modifiers: Default::default(),
            });
        } else {
            self.desk.settings = false;
            g.events.push(egui::Event::PointerGone);
            self.grab(g, true);
        }
    }
}
/// The finest look worth having in this window.
fn finest(g: &Glass) -> usize {
    match g.points {
        ..1.2 => 3,
        ..1.8 => 4,
        _ => 5,
    }
}
/// Time the picture and settle on a look: the finest that leaves room to spare.
fn fit(g: &Glass, r: &mut Renderer, b: &mut Beach) -> (usize, f32) {
    let t = g.dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: g.config.width,
            height: g.config.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: g.format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = t.create_view(&Default::default());
    let mut time = |l: usize| {
        r.set_look(Look::ALL[l]);
        let (w, h) = g.size(Look::ALL[l]);
        let p = &mut *b.play_mut();
        let mut best = f32::INFINITY;
        // the first one makes things that are kept from then on
        for n in 0..4 {
            let t0 = Instant::now();
            r.render(&mut p.st.s, &mut p.st.c, &view, w, h);
            r.wait();
            let ms = t0.elapsed().as_secs_f32() * 1e3;
            if n > 0 {
                best = best.min(ms);
            }
            if ms > 400.0 {
                return best.min(ms);
            }
        }
        best
    };
    let mut l = 2;
    let mut ms = time(l);
    if ms > LIMIT {
        while l > 0 && ms > LIMIT {
            // far too slow: no use in trying the ones between
            l = if ms > 400.0 { 0 } else { l - 1 };
            ms = time(l);
        }
    } else {
        while l < finest(g) && ms < LIMIT * 0.62 {
            let next = time(l + 1);
            if next > LIMIT {
                break;
            }
            (l, ms) = (l + 1, next);
        }
    }
    (l, ms)
}

struct App {
    o: Options,
    run: Option<Run>,
    failed: Option<Failure>,
}
struct Run {
    glass: Glass,
    beach: Option<Box<Shoreline>>,
    /// pages of waiting shown so far
    waited: u32,
}
impl Run {
    fn draw(&mut self, o: &Options) {
        let g = &mut self.glass;
        if let Some(b) = &mut self.beach {
            return b.frame(g);
        }
        // the second page is on its way once the first is there to be seen
        if self.waited < 3 {
            if let Some((t, v)) = g.next() {
                g.panels(&v, true, panels::wait);
                g.queue.present(t);
                self.waited += 1;
            }
            return;
        }
        let mut b = Box::new(Shoreline::new(g, o));
        if o.play {
            b.grab(g, true);
            if !b.hushed {
                b.sound(true);
            }
        }
        if b.desk.auto {
            let look = Look::ALL[b.desk.look].name;
            println!("{look} picture: {:.1} ms on this machine", b.times.start);
        }
        println!("Esc for the menu and the keys, Tab for the settings");
        b.last = Instant::now();
        self.beach = Some(b);
    }
}
impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.run.is_none() {
            match Glass::new(el, &self.o) {
                Ok(glass) => {
                    self.run = Some(Run {
                        glass,
                        beach: None,
                        waited: 0,
                    })
                }
                Err(e) => {
                    self.failed = Some(e);
                    el.exit();
                }
            }
        }
    }
    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
        let Some(run) = &mut self.run else { return };
        let g = &mut run.glass;
        match e {
            WindowEvent::CloseRequested => return el.exit(),
            WindowEvent::RedrawRequested => return run.draw(&self.o),
            WindowEvent::Resized(s) => {
                (g.config.width, g.config.height) = (s.width.max(1), s.height.max(1));
                g.surface.configure(&g.dev, &g.config);
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => g.points = scale_factor as f32,
            WindowEvent::CursorMoved { position, .. } => {
                g.mouse = egui::pos2(position.x as f32, position.y as f32) / g.points;
                if !run.beach.as_ref().is_some_and(|b| b.grabbed) {
                    g.events.push(egui::Event::PointerMoved(g.mouse));
                }
            }
            WindowEvent::CursorLeft { .. } => g.events.push(egui::Event::PointerGone),
            _ => {}
        }
        let Some(b) = &mut run.beach else { return };
        match e {
            WindowEvent::Focused(false) if b.playing() && b.desk.menu.is_none() => {
                b.open(g, Menu::Paused)
            }
            WindowEvent::Moved(_) => {
                b.refresh = g.refresh();
                b.steps.refresh = b.refresh;
            }
            WindowEvent::Resized(_) => b.judge.cut(),
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(k) = event.physical_key {
                    b.key(g, k, event.state == ElementState::Pressed, event.repeat);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                b.button(g, button, state == ElementState::Pressed);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 40.0,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32,
                };
                let d = &mut b.beach.play_mut().orbit.d;
                *d = (*d * (1.0 - y * 0.001)).clamp(1.2, 12.0);
            }
            _ => {}
        }
    }
    fn device_event(&mut self, _: &ActiveEventLoop, _: winit::event::DeviceId, e: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (x, y) } = e
            && let Some(b) = self.run.as_mut().and_then(|r| r.beach.as_mut())
            && b.grabbed
        {
            b.beach.play_mut().turn_by(x as f32, y as f32);
        }
    }
    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let Some(run) = &self.run else { return };
        // an even 60 on a faster screen: let one refresh go by, and be back a little before the next
        if let Some(b) = &run.beach
            && b.judge.half
        {
            let due = b.last + Duration::from_secs_f32((b.refresh * 2.0 - 0.0015).max(0.0));
            if Instant::now() < due {
                return el.set_control_flow(ControlFlow::WaitUntil(due));
            }
        }
        el.set_control_flow(ControlFlow::Poll);
        run.glass.window.request_redraw();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn steps_are_even_and_keep_the_time() {
        let mut s = Steps {
            refresh: 1.0 / 120.0,
            ..Default::default()
        };
        let (mut real, mut told) = (0.0, 0.0);
        for n in 0..2000 {
            // 60 a second, up to 2 ms early or late
            let dt = 1.0 / 60.0 + 0.002 * (n as f32 * 1.7).sin();
            real += dt;
            let d = s.next(dt);
            told += d;
            if n > 60 {
                assert!((d - 1.0 / 60.0).abs() < 1e-5, "{n}: {d}");
            }
        }
        assert!((real - told).abs() < 0.02, "{real} {told}");
    }
    #[test]
    fn an_unsteady_screen_gets_the_time_as_it_is() {
        let mut s = Steps {
            refresh: 1.0 / 60.0,
            ..Default::default()
        };
        assert!((0..200).all(|_| s.next(0.0205) == 0.0205));
    }
    #[test]
    fn only_a_card_that_stays_late_gets_a_lighter_picture() {
        let run = |dt: f32, sand: f32, card: f32| {
            let mut j = Judge {
                top: 4,
                ..Default::default()
            };
            (0..600).find_map(|_| j.next(dt, 1.0 / 60.0, sand, card, 3, true))
        };
        assert_eq!(run(1.0 / 60.0, 3.0, 9.0), None);
        assert_eq!(run(1.0 / 30.0, 3.0, 25.0), Some(2));
        // the sand is what takes long: a lighter picture would not help
        assert_eq!(run(1.0 / 30.0, 25.0, 25.0), None);
        // the card is idle: something else holds things up
        assert_eq!(run(1.0 / 30.0, 3.0, 4.0), None);
    }
}
