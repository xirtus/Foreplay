//! The program to walk into the snow with: `cargo run --release -p foreplay-snow --features app --bin snowfield`.
//! Whoever has people to put in it calls [`run`] with them (`snowfight` in `foreplay-showcase`).
//!
//! - no arguments: a window to play in
//! - `--shots DIR`: play a fixed scene without a window and save its pictures there
//! - `--bench`: time that scene, simulation and drawing apart
//! - `--until 200`: stop that scene after so many frames
//! - `--browser`: resolve everything as coarsely as the browser version does
//! - `--size 1920x1080` in real pixels, `--temp -3`, `--light golden|noon|blue`
//! - `--igloo 0,6`: a finished igloo stands there
//! - `--weather 4,60`: before the scene, so many seconds at so many degrees (repeat it: a thaw, then a frost)
//! - `--at 0,9,0`: start the scene there, turned so many degrees
//! - `--film 100,220`: with `--shots`, save these frames instead, 30 for each second
//!   (`--film 100,2200,60`: only every 60th of the scene's 60 a second, to look a long scene over)
//! - `--beside 1,60,3.5`: with `--shots`, the camera goes along with rival 1 (3 is the walker), so many degrees from
//!   where they face at first and so many metres away
//! - `--cat 3.6,2,4.4,0,0.9,0.2,34`: with `--shots`, the camera goes along with the snowcat: its place and what it
//!   looks at, both seen from the machine (left, up, ahead), and degrees of view
//! - `--sound FILE.wav`: with the fixed scene, write what it sounds like
use bevy_math::Vec2;
use crate::Detail;
use crate::play::fight::Level;
use crate::play::folk::Cast;
use crate::play::foley::{self, Foley};
use crate::play::igloo::Igloo;
use crate::play::show::{ACTS, Show, Sky};
use crate::play::{Event, Input, Play, View};
use crate::render::{Light, Look, Renderer};
use std::sync::Mutex;
use std::{collections::VecDeque, sync::Arc, time::Instant};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

pub type Failure = Box<dyn std::error::Error>;
/// Makes the people who play the rivals; `None` leaves the drawn figures.
pub type Invite = fn() -> Option<Box<dyn Cast>>;

struct Options {
    detail: Detail,
    look: Look,
    size: Option<(u32, u32)>,
    temp: f32,
    weather: Vec<(f32, f32)>,
    at: Option<(f32, f32, f32)>,
    igloo: Option<(f32, f32)>,
    light: Light,
    shots: Option<String>,
    only: Option<String>,
    bench: bool,
    until: u32,
    film: Option<(u32, u32)>,
    every: u32,
    beside: Option<(usize, f32, f32)>,
    cat: Option<[f32; 7]>,
    watch: Option<(f32, f32)>,
    sound: Option<String>,
    fight: Option<Level>,
    show: Option<usize>,
}
fn light(s: Sky) -> Light {
    match s {
        Sky::Golden => Light::golden(),
        Sky::Noon => Light::noon(),
        Sky::Blue => Light::blue(),
    }
}
fn options() -> Result<Options, Failure> {
    let mut o = Options {
        detail: Detail::FINE,
        look: Look::FINE,
        size: None,
        temp: -3.0,
        weather: vec![],
        at: None,
        igloo: None,
        light: Light::golden(),
        shots: None,
        only: None,
        bench: false,
        until: 690,
        film: None,
        every: 2,
        beside: None,
        cat: None,
        watch: None,
        sound: None,
        fight: None,
        show: None,
    };
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        let mut value = || a.next().ok_or_else(|| format!("{k} needs a value"));
        match k.as_str() {
            "--browser" => (o.detail, o.look) = (Detail::BROWSER, Look::BROWSER),
            "--bench" => o.bench = true,
            "--shots" => o.shots = Some(value()?),
            "--only" => o.only = Some(value()?),
            "--watch" => {
                let v = value()?;
                let (d, t) = v.split_once(',').unwrap_or((&v, "0"));
                o.watch = Some((d.parse()?, t.parse::<f32>()?.to_radians()));
            }
            "--sound" => o.sound = Some(value()?),
            "--show" => o.show = Some(value()?.parse::<usize>()?.saturating_sub(1)),
            "--fight" => {
                o.fight = Some(Level::parse(&value()?).ok_or("--fight takes easy, normal or hard")?)
            }
            "--beside" => {
                let v = value()?;
                let n: Vec<f32> = v.split(',').map(str::parse).collect::<Result<_, _>>()?;
                let [who, turn, far] = n[..] else { return Err("--beside wants who,degrees,metres".into()) };
                o.beside = Some((who as usize, turn.to_radians(), far));
            }
            "--cat" => {
                let n: Vec<f32> = value()?.split(',').map(str::parse).collect::<Result<_, _>>()?;
                o.cat = Some(n.try_into().map_err(|_| "--cat wants seven numbers")?);
            }
            "--film" => {
                let v = value()?;
                let (a, b) = v.split_once(',').ok_or("--film wants its first and last frame")?;
                let (b, every) = b.split_once(',').unwrap_or((b, "2"));
                let (a, b) = (a.parse()?, b.parse()?);
                o.every = every.parse::<u32>()?.max(1);
                (o.film, o.until) = (Some((a, b)), b);
            }
            "--until" => o.until = value()?.parse()?,
            "--temp" => o.temp = value()?.parse()?,
            "--at" => {
                let v = value()?;
                let mut n = v.split(',').map(str::parse::<f32>);
                let mut n = || n.next().ok_or("--at wants x,z,degrees");
                o.at = Some((n()??, n()??, n()??.to_radians()));
            }
            "--igloo" => {
                let v = value()?;
                let (x, z) = v.split_once(',').ok_or("--igloo wants x,z")?;
                o.igloo = Some((x.parse()?, z.parse()?));
            }
            "--weather" => {
                let v = value()?;
                let (t, s) = v.split_once(',').ok_or("--weather wants degrees,seconds")?;
                o.weather.push((t.parse()?, s.parse()?));
            }
            "--size" => {
                let v = value()?;
                let (w, h) = v.split_once('x').ok_or("--size takes WIDTHxHEIGHT")?;
                o.size = Some((w.parse()?, h.parse()?));
            }
            "--light" => {
                o.light = match value()?.as_str() {
                    "noon" => Light::noon(),
                    "blue" => Light::blue(),
                    _ => Light::golden(),
                }
            }
            _ => return Err(format!("unknown option {k}").into()),
        }
    }
    Ok(o)
}
/// The whole program, with the options of the command line.
///
/// # Errors
/// An option that is not understood, no graphics, or a picture that cannot be saved.
pub fn run(invite: Invite) -> Result<(), Failure> {
    run_with_wind(invite, None)
}

/// Like [run], with optional spatial wind from the host for live and offline scenes.
///
/// # Errors
/// Returns the same option, graphics and file errors as [run].
pub fn run_with_wind(invite: Invite, air: Option<crate::play::AirSampler>) -> Result<(), Failure> {
    let o = options()?;
    if o.shots.is_some() || o.bench {
        return scene(&o, invite, air);
    }
    let el = EventLoop::new()?;
    let mut app = App {
        o,
        invite,
        air,
        run: None,
        input: Input::default(),
        keys: Default::default(),
        held: false,
        slow: false,
        failed: None,
    };
    el.run_app(&mut app)?;
    app.failed.map_or(Ok(()), Err)
}
fn device(
    instance: &wgpu::Instance,
    surface: Option<&wgpu::Surface<'_>>,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue), Failure> {
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: surface,
        ..Default::default()
    }))?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("snowfield"),
        required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
        required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
        ..Default::default()
    }))?;
    Ok((adapter, device, queue))
}

// ---- a fixed scene, for pictures and timings ----
/// frame, and what changes there
type Cue = (u32, fn(&mut Play, &mut Input));
const CUES: &[Cue] = &[
    (0, |p, _| p.pitch = -0.06),
    (31, |p, i| {
        (p.yaw, p.pitch) = (-1.6, -0.75);
        i.scoop = true
    }),
    (150, |_, i| i.scoop = false),
    (200, |p, _| (p.yaw, p.pitch) = (0.0, -0.5)),
    (215, |_, i| i.fire = true),
    (255, |_, i| i.fire = false),
    (290, |p, i| {
        (p.yaw, p.pitch) = (1.2, -0.2);
        i.walk.x = 1.0
    }),
    (400, |_, i| i.walk.x = 0.0),
    (410, |p, _| (p.yaw, p.pitch) = (4.0, -0.55)),
    (470, |p, i| {
        (p.yaw, p.pitch) = (4.6, -0.7);
        i.scoop = true
    }),
    (540, |_, i| i.scoop = false),
    (600, |p, _| p.pitch = -0.45),
    (605, |_, i| i.fire = true),
    (640, |_, i| i.fire = false),
    // past the timed scene (`--until 1060`): roll a big ball and leave it
    (700, |p, i| {
        // towards the middle of the clearing, where nothing is in the way
        let b = p.body.pos;
        (p.yaw, p.pitch) = (b.x.atan2(b.y), -0.8);
        i.roll = true
    }),
    (701, |_, i| {
        i.roll = false;
        i.walk.x = 1.0
    }),
    (1000, |_, i| i.walk.x = 0.0),
    (1015, |_, i| i.roll = true),
    (1016, |_, i| i.roll = false),
    (1017, |_, i| i.walk.x = -1.0),
    (1050, |p, i| {
        i.walk.x = 0.0;
        p.pitch = -0.55
    }),
    // the shovel: cut a load, heave it, cut another and lay it as a block
    (1062, |p, i| {
        i.shovel = true;
        p.yaw += 1.2;
        p.pitch = -0.45
    }),
    (1063, |_, i| i.shovel = false),
    (1070, |_, i| i.fire = true),
    (1072, |_, i| i.fire = false),
    (1118, |_, i| i.fire = true),
    (1120, |_, i| i.fire = false),
    (1150, |_, i| i.fire = true),
    (1152, |_, i| i.fire = false),
    (1195, |p, _| p.yaw -= 0.5),
    (1196, |_, i| i.scoop = true),
    (1198, |_, i| i.scoop = false),
    // an igloo: set the first block, then (to keep the run short) all but the last few
    (1232, |_, i| i.shovel = true),
    (1233, |p, i| {
        i.shovel = false;
        p.yaw += 2.2;
        p.pitch = -0.2
    }),
    (1236, |_, i| i.igloo = true),
    (1237, |_, i| i.igloo = false),
    (1255, |_, i| i.fire = true),
    (1257, |_, i| i.fire = false),
    (1291, |p, _| {
        if let Some(g) = p.igloo.as_mut() {
            g.placed = g.blocks.len() - 4;
            g.changes += 1;
        }
    }),
    (1300, |_, i| i.fire = true),
    (1302, |_, i| i.fire = false),
    // the snowcat: turn round, climb in, plough across the clearing, climb out
    (1320, |p, i| {
        p.yaw += 2.6;
        i.igloo = true
    }),
    (1321, |_, i| {
        i.igloo = false;
        i.cat = true
    }),
    (1322, |p, i| {
        i.cat = false;
        i.walk.x = 1.0;
        p.pitch = 0.1
    }),
    (1420, |_, i| i.walk.y = 0.4),
    (1470, |_, i| i.walk = Vec2::ZERO),
    (1500, |_, i| i.cat = true),
    (1501, |p, i| {
        i.cat = false;
        p.yaw += 1.9;
        p.pitch = -0.25
    }),
    // a snowball fight: back to the start, facing Juniper's wall, and keep throwing
    (1540, |p, i| {
        p.warp(Vec2::new(9.0, 9.4), 0.0);
        p.cat.warp(-14.0, -14.0, 0.0);
        i.fight = true
    }),
    (1541, |p, i| {
        i.fight = false;
        p.yaw = (-0.6f32).atan2(5.0);
        p.pitch = -0.12
    }),
];
const SHOTS: &[(u32, &str)] = &[
    (30, "arena"),
    (43, "scoop"),
    (52, "lift"),
    (195, "ball"),
    (250, "windup"),
    (264, "burst"),
    (275, "fall"),
    (360, "walk"),
    (460, "prints"),
    (658, "splash"),
    (690, "crater"),
    (980, "rolling"),
    (1060, "rolled"),
    (1090, "cut"),
    (1115, "loaded"),
    (1132, "heave"),
    (1230, "laid"),
    (1290, "block"),
    (1318, "igloo"),
    (1400, "snowcat"),
    (1460, "ploughing"),
    (1530, "ploughed"),
    (1640, "rivals"),
    (1760, "fight"),
];

fn scene(o: &Options, invite: Invite, air: Option<crate::play::AirSampler>) -> Result<(), Failure> {
    let (adapter, dev, queue) = device(&wgpu::Instance::default(), None)?;
    println!(
        "{} ({:?})",
        adapter.get_info().name,
        adapter.get_info().backend
    );
    let mut p = Play::new(o.detail, o.temp);
    p.sample_air = air;
    if let Some((x, z)) = o.igloo {
        let mut g = Igloo::new(&mut p.snow, x, z, 0.0);
        (g.placed, g.changes) = (g.blocks.len(), 1);
        p.igloo = Some(g);
    }
    for &(t, s) in &o.weather {
        p.weather(t, s);
    }
    p.watch = o.watch;
    if let Some((x, z, yaw)) = o.at {
        p.warp(Vec2::new(x, z), yaw);
    }
    let cast = invite();
    let guests = cast.is_some();
    if let Some(c) = cast {
        p.invite(c);
    }
    p.set_fight(o.fight);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut r = Renderer::new(dev, queue, format, o.look, &mut p.snow);
    r.light = o.light;
    let (w, h) = o.size.unwrap_or((1920, 1080));
    let t = r.dev.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = t.create_view(&Default::default());
    let mut i = Input::default();
    let mut beside = None;
    let mut did = vec![];
    let mut show = Show::default();
    if let Some(n) = o.show {
        show.go(&mut p, n);
    }
    let (mut sim, mut hand, mut draw) = (vec![], vec![], vec![]);
    let (mut heard, mut tape) = (Foley::new(48000.0), vec![]);
    for n in 0..=o.until {
        let snap = show.snap(1.0 / 60.0);
        if show.on {
            i = show.step(&mut p, 1.0 / 60.0);
            // A film of one scene ends with it.
            if o.film.is_some() && Some(show.act) != o.show.map(|n| n % ACTS.len()) {
                break;
            }
            r.light = light(show.sky());
        } else {
            for (_, f) in CUES.iter().filter(|c| c.0 == n) {
                f(&mut p, &mut i);
            }
        }
        if let Some((who, turn, far)) = o.beside {
            // looks at where they are, a little late and never at a step or a breath
            let b = p.fight.rivals.get(who).map_or(&p.body, |f| &f.body);
            let to = bevy_math::Vec3::new(b.pos.x, p.snow.f.surf(b.pos.x, b.pos.y), b.pos.y);
            let (at, way) = beside.get_or_insert((to, b.yaw + turn));
            *at = at.lerp(to, 1.0 - (-1.0f32 / 60.0 * 2.0).exp());
            let eye = *at + bevy_math::Vec3::new(way.sin() * far, 0.0, way.cos() * far);
            let floor = p.snow.f.surf(eye.x, eye.z) + 0.5;
            let eye = eye.with_y((at.y + 1.35).max(floor));
            p.view = Some(View { p: eye, at: *at + bevy_math::Vec3::Y * 0.85, fov: 42.0 });
            p.fight.demo = true;
        }
        let t0 = Instant::now();
        p.update(1.0 / 60.0, &i);
        if let Some([x, y, z, a, b, c, fov]) = o.cat.filter(|_| p.cat.here) {
            let to = |v| crate::play::machine::inside(&p.cat, v);
            p.view = Some(View { p: to(bevy_math::Vec3::new(x, y, z)), at: to(bevy_math::Vec3::new(a, b, c)), fov });
        }
        sim.push(t0.elapsed().as_secs_f32() * 1e3);
        if o.beside.is_some() {
            // what there is to film, and when
            let doing: Vec<_> = p.fight.rivals.iter().map(|f| f.doing()).collect();
            if doing != did {
                println!("{n}: {}", doing.join(", "));
                did = doing;
            }
            for e in &p.events {
                if let Event::Struck { who, by, .. } = e {
                    println!("{n}: {by} hits {who}");
                }
            }
        }
        if o.sound.is_some() {
            let e = p.eye();
            heard.temp = p.snow.f.temp;
            if p.sample_air.is_some() {
                let w = p.snow.d.wind;
                heard.set_wind(w.x.hypot(w.z));
            }
            heard.hear(&p.events, e.p, e.q);
            let at = tape.len();
            tape.resize(at + 1600, 0.0);
            heard.mix(&mut tape[at..]);
        }
        let wanted = |name: &str| {
            o.only
                .as_ref()
                .is_none_or(|k| k.split(',').any(|k| name.starts_with(k)))
        };
        let shot: Option<(u32, String)> = if let Some((from, _)) = o.film {
            (n >= from && (n - from).is_multiple_of(o.every)).then(|| (n, format!("film-{:04}", (n - from) / o.every)))
        } else if o.show.is_some() {
            snap.filter(|s| wanted(s)).map(|s| (n, s))
        } else {
            SHOTS
                .iter()
                .find(|s| s.0 == n && wanted(s.1))
                .map(|s| (s.0, s.1.to_string()))
        };
        if guests && o.shots.is_some() && !o.bench {
            // cloth falls into its folds on the way, not at once
            p.frame(&mut r);
            // what was handed over waits in memory until it is sent
            r.queue.submit([]);
            r.wait();
        }
        if shot.is_some() && o.shots.is_some() && !o.bench && !guests {
            // the window meshes changed built snow a few bricks a frame; a picture taken after many
            // frames without drawing catches up first, as the window would have
            for _ in 0..64 {
                p.frame(&mut r);
            }
        }
        if o.bench || (shot.is_some() && o.shots.is_some()) {
            let t0 = Instant::now();
            let f = p.frame(&mut r);
            r.render(&mut p.snow, &f, &view, w, h);
            hand.push(t0.elapsed().as_secs_f32() * 1e3);
            r.wait();
            draw.push(t0.elapsed().as_secs_f32() * 1e3);
        }
        if let (Some((_, name)), Some(dir)) = (shot, &o.shots) {
            std::fs::create_dir_all(dir)?;
            image::RgbaImage::from_raw(w, h, r.read(&t))
                .ok_or("the picture came back incomplete")?
                .save(format!("{dir}/{name}.png"))?;
            let e = p.eye().p;
            println!(
                "{name} {n}: eye {:.3} {:.3} {:.3}, ball {:.1} cm {:.0} g, rolled {:.0} cm {:.1} kg at {:.2} {:.2} {:.2}, flowing {}, grains {}, lumps {}, drift {:.3} kg",
                e.x,
                e.y,
                e.z,
                p.arms.r * 200.0,
                p.arms.kg * 1e3,
                p.roller.r * 200.0,
                p.roller.kg,
                p.roller.p.x,
                p.roller.p.y,
                p.roller.p.z,
                p.snow.flowing(),
                p.snow.d.g.len(),
                p.snow.d.l.len(),
                p.drift()
            );
        }
    }
    if let Some(f) = &o.sound {
        std::fs::write(f, foley::wav(&tape, 48000))?;
        println!("sound: {f}, {:.1} s", tape.len() as f32 / 96000.0);
    }
    if o.bench {
        println!("setting up the picture: {:.0} ms, once", hand.remove(0));
        draw.remove(0);
    }
    for (name, mut v) in [
        ("snow", sim),
        ("handing it to the graphics card", hand),
        ("until the picture is done", draw),
    ] {
        v.sort_by(f32::total_cmp);
        if let Some(max) = v.last() {
            println!(
                "{name}: median {:.2} ms, 99th percentile {:.2} ms, slowest {max:.2} ms over {} frames",
                v[v.len() / 2],
                v[v.len() * 99 / 100],
                v.len()
            );
        }
    }
    Ok(())
}

// ---- the window ----
struct Run {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    view_format: wgpu::TextureFormat,
    r: Renderer,
    p: Play,
    last: Instant,
    times: VecDeque<f32>,
    titled: Instant,
    sim: f32,
    /// sounds are started here and played by the audio thread's own mixer
    foley: Foley,
    ears: Option<(Arc<Mutex<Foley>>, cpal::Stream)>,
    /// the showcase, when it is running, plays instead of the keys
    show: Show,
    /// the light chosen with 1 2 3, to go back to after the showcase
    light: Light,
}
struct App {
    o: Options,
    invite: Invite,
    air: Option<crate::play::AirSampler>,
    run: Option<Run>,
    input: Input,
    /// forwards, back, left, right
    keys: [bool; 4],
    held: bool,
    slow: bool,
    failed: Option<Failure>,
}
impl App {
    fn start(&self, el: &ActiveEventLoop) -> Result<Run, Failure> {
        let size: winit::dpi::Size = match self.o.size {
            Some(s) => winit::dpi::PhysicalSize::<u32>::from(s).into(),
            None => winit::dpi::LogicalSize::new(1280, 720).into(),
        };
        let window = Arc::new(
            el.create_window(
                Window::default_attributes()
                    .with_title("Snowfield")
                    .with_inner_size(size),
            )?,
        );
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone())?;
        let (adapter, dev, queue) = device(&instance, Some(&surface))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("this display cannot show the picture")?;
        // the picture is finished with its own curve, so it goes out as it is
        let view_format = config.format.remove_srgb_suffix();
        config.view_formats = vec![view_format];
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&dev, &config);
        let mut p = Play::new(self.o.detail, self.o.temp);
        p.sample_air = self.air;
        for &(t, s) in &self.o.weather {
            p.weather(t, s);
        }
        if let Some(c) = (self.invite)() {
            p.invite(c);
        }
        p.set_fight(self.o.fight);
        let mut r = Renderer::new(dev, queue, view_format, self.o.look, &mut p.snow);
        r.light = self.o.light;
        let mut show = Show::default();
        if let Some(n) = self.o.show {
            show.go(&mut p, n);
        }
        println!(
            "{}: WASD walk, Shift run, Space jump, Q crouch. Right mouse or R scoops, left mouse or E winds up and throws, F packs, N sets the ball down, G smooths a wall, B rolls a big ball, V takes the shovel (left cuts and heaves, right lays a block), I builds an igloo (left sets each block), C drives the snowcat (Q lifts the blade), P starts or ends a snowball fight against three rivals, H plays the showcase (Space for the next scene). T slow motion, M sound, 1 2 3 light, Esc lets go of the mouse.",
            adapter.get_info().name
        );
        Ok(Run {
            window,
            surface,
            config,
            view_format,
            r,
            p,
            last: Instant::now(),
            times: VecDeque::new(),
            titled: Instant::now(),
            sim: 0.0,
            foley: Foley::new(48000.0),
            ears: ears(),
            show,
            light: self.o.light,
        })
    }
    fn hold(&mut self, on: bool) {
        let Some(run) = &self.run else { return };
        self.held = on;
        let w = &run.window;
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
    fn draw(&mut self) {
        let Some(run) = &mut self.run else { return };
        let dt = run.last.elapsed().as_secs_f32();
        run.last = Instant::now();
        let k = |a: usize, b: usize| self.keys[a] as i32 as f32 - self.keys[b] as i32 as f32;
        self.input.walk = Vec2::new(k(0, 1), k(3, 2));
        let dt = dt * if self.slow { 0.25 } else { 1.0 };
        if run.show.on {
            let i = run.show.step(&mut run.p, dt.min(1.0 / 24.0));
            run.r.light = light(run.show.sky());
            run.p.update(dt, &i);
        } else {
            run.p.update(dt, &self.input);
        }
        (
            self.input.jump,
            self.input.pack,
            self.input.put,
            self.input.roll,
            self.input.shovel,
            self.input.igloo,
            self.input.cat,
            self.input.fight,
        ) = (false, false, false, false, false, false, false, false);
        run.sim += (run.last.elapsed().as_secs_f32() * 1e3 - run.sim) * 0.1;
        if let Some((mix, _)) = &run.ears {
            let e = run.p.eye();
            run.foley.temp = run.p.snow.f.temp;
            run.foley.hear(&run.p.events, e.p, e.q);
            let started = run.foley.take();
            if let Ok(mut m) = mix.lock() {
                m.give(started);
                m.on = run.foley.on;
                if run.p.sample_air.is_some() {
                    let w = run.p.snow.d.wind;
                    m.set_wind(w.x.hypot(w.z));
                }
            }
        }
        use wgpu::CurrentSurfaceTexture as C;
        let out = match run.surface.get_current_texture() {
            C::Success(t) | C::Suboptimal(t) => t,
            C::Outdated | C::Lost => {
                run.surface.configure(&run.r.dev, &run.config);
                return;
            }
            _ => return,
        };
        let view = out.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(run.view_format),
            ..Default::default()
        });
        let f = run.p.frame(&mut run.r);
        run.r.render(
            &mut run.p.snow,
            &f,
            &view,
            run.config.width,
            run.config.height,
        );
        run.r.queue.present(out);
        run.times.push_back(dt * 1e3);
        if run.times.len() > 240 {
            run.times.pop_front();
        }
        if run.titled.elapsed().as_secs_f32() > 0.5 {
            run.titled = Instant::now();
            let n = run.times.len() as f32;
            let (mean, worst) = (
                run.times.iter().sum::<f32>() / n,
                run.times.iter().copied().fold(0.0, f32::max),
            );
            let a = &run.p.arms;
            let ball = if a.has() {
                format!("{:.0} g ball, {:.1} cm", a.kg * 1e3, a.r * 200.0)
            } else {
                "empty hands".into()
            };
            let fight = if run.p.fight.on {
                format!(" | {}", run.p.fight.board())
            } else {
                String::new()
            };
            let fight = if run.show.on {
                format!(
                    " | Showcase {}/{}: {} — {}",
                    run.show.act + 1,
                    ACTS.len(),
                    ACTS[run.show.act].name,
                    run.show.note
                )
            } else {
                fight
            };
            run.window.set_title(&format!(
                "Snowfield: {:.0} frames a second, slowest {worst:.0} ms, snow {:.1} ms, {:+.0} °C, {ball}{fight}",
                1e3 / mean,
                run.sim,
                run.p.snow.f.temp
            ));
        }
    }
    fn key(&mut self, k: KeyCode, down: bool, repeat: bool) {
        let i = &mut self.input;
        match k {
            KeyCode::KeyW | KeyCode::ArrowUp => self.keys[0] = down,
            KeyCode::KeyS | KeyCode::ArrowDown => self.keys[1] = down,
            KeyCode::KeyA | KeyCode::ArrowLeft => self.keys[2] = down,
            KeyCode::KeyD | KeyCode::ArrowRight => self.keys[3] = down,
            KeyCode::ShiftLeft | KeyCode::ShiftRight => i.run = down,
            KeyCode::KeyQ => i.crouch = down,
            KeyCode::KeyR => i.scoop = down,
            KeyCode::KeyE => i.fire = down,
            KeyCode::KeyG => i.smooth = down,
            _ if !down || repeat => {}
            KeyCode::Space => match &mut self.run {
                Some(run) if run.show.on => {
                    let next = run.show.act + 1;
                    run.show.go(&mut run.p, next);
                }
                _ => i.jump = true,
            },
            KeyCode::KeyF => i.pack = true,
            KeyCode::KeyN => i.put = true,
            KeyCode::KeyB => i.roll = true,
            KeyCode::KeyV => i.shovel = true,
            KeyCode::KeyI => i.igloo = true,
            KeyCode::KeyC => i.cat = true,
            KeyCode::KeyP => i.fight = true,
            KeyCode::KeyH => {
                if let Some(run) = &mut self.run {
                    if run.show.on {
                        run.show.stop(&mut run.p);
                        run.r.light = run.light;
                        run.p.reset(self.o.temp);
                    } else {
                        run.show.go(&mut run.p, 0);
                    }
                }
            }
            KeyCode::Minus | KeyCode::Equal => {
                if let Some(run) = &mut self.run {
                    let by = if k == KeyCode::Equal { 1.0 } else { -1.0 };
                    let t = (run.p.snow.f.temp + by).clamp(-18.0, 8.0);
                    run.p.set_temp(t);
                    if !run.show.on {
                        self.o.temp = t;
                    }
                }
            }
            KeyCode::KeyT => self.slow = !self.slow,
            KeyCode::KeyM => {
                if let Some(run) = &mut self.run {
                    run.foley.on = !run.foley.on;
                }
            }
            KeyCode::Escape => self.hold(false),
            KeyCode::Digit1 | KeyCode::Digit2 | KeyCode::Digit3 => {
                if let Some(r) = &mut self.run {
                    r.r.light = match k {
                        KeyCode::Digit1 => Light::golden(),
                        KeyCode::Digit2 => Light::noon(),
                        _ => Light::blue(),
                    };
                    r.light = r.r.light;
                }
            }
            _ => {}
        }
    }
}
impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.run.is_none() {
            match self.start(el) {
                Ok(r) => self.run = Some(r),
                Err(e) => {
                    self.failed = Some(e);
                    el.exit();
                }
            }
        }
    }
    fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, e: WindowEvent) {
        match e {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Focused(false) => self.hold(false),
            WindowEvent::Resized(s) => {
                if let Some(r) = &mut self.run {
                    (r.config.width, r.config.height) = (s.width.max(1), s.height.max(1));
                    r.surface.configure(&r.r.dev, &r.config);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(k) = event.physical_key {
                    self.key(k, event.state == ElementState::Pressed, event.repeat);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let down = state == ElementState::Pressed;
                if down && !self.held {
                    self.hold(true);
                } else if button == MouseButton::Right {
                    self.input.scoop = down;
                } else if button == MouseButton::Left {
                    self.input.fire = down;
                }
            }
            WindowEvent::RedrawRequested => self.draw(),
            _ => {}
        }
    }
    fn device_event(&mut self, _: &ActiveEventLoop, _: winit::event::DeviceId, e: DeviceEvent) {
        if let (DeviceEvent::MouseMotion { delta: (x, y) }, true, Some(r)) =
            (e, self.held, &mut self.run)
        {
            r.p.yaw -= x as f32 * 0.0021;
            r.p.pitch = (r.p.pitch - y as f32 * 0.0021).clamp(-1.45, 1.35);
        }
    }
    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(r) = &self.run {
            r.window.request_redraw();
        }
    }
}

/// The default speakers, playing what the window's `Foley` starts. None without any.
fn ears() -> Option<(Arc<Mutex<Foley>>, cpal::Stream)> {
    use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
    let device = cpal::default_host().default_output_device()?;
    let def = device.default_output_config().ok()?;
    let rate = def.sample_rate();
    let config = cpal::StreamConfig {
        channels: 2,
        sample_rate: rate,
        buffer_size: cpal::BufferSize::Default,
    };
    let mix = Arc::new(Mutex::new(Foley::new(rate as f32)));
    let m = mix.clone();
    let err = |e| eprintln!("sound: {e}");
    let stream = match def.sample_format() {
        cpal::SampleFormat::F32 => device.build_output_stream(
            config,
            move |d: &mut [f32], _: &cpal::OutputCallbackInfo| {
                if let Ok(mut f) = m.lock() {
                    f.mix(d);
                }
            },
            err,
            None,
        ),
        cpal::SampleFormat::I16 => {
            let mut buf = vec![];
            device.build_output_stream(
                config,
                move |d: &mut [i16], _: &cpal::OutputCallbackInfo| {
                    buf.resize(d.len(), 0.0);
                    if let Ok(mut f) = m.lock() {
                        f.mix(&mut buf);
                    }
                    for (o, s) in d.iter_mut().zip(&buf) {
                        *o = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                    }
                },
                err,
                None,
            )
        }
        _ => return None,
    }
    .ok()?;
    stream.play().ok()?;
    Some((mix, stream))
}
