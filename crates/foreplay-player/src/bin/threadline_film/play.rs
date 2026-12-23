// SPDX-License-Identifier: MPL-2.0
//! Windowed Rainslot ride. Capture and play share the entire film pass up
//! through the lens. Only capture copies pixels back to the CPU.
use super::{
    Mesh,
    camera::View,
    donors::Donors,
    render::FilmRenderer,
    ride::{self, RideSession},
};
use foreplay_audio::{CpalAudioDriver, SAMPLE_RATE};
use foreplay_render::{SurfaceSwapchainPresenter, WgpuRenderDevice};
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId, WindowLevel},
};

#[path = "play/controls.rs"]
mod controls;
#[path = "play/foley.rs"]
mod foley;
#[path = "play/hud.rs"]
mod hud;
#[path = "../../presentation.rs"]
mod presentation;

pub const HELP: &str = "threadline_film play --bike BIKE.glb --rider ANDREAS.glb
    [--view chase|pov] [--smoke] [--oxide] [--oxide-load FILE] [--oxide-save FILE]

W/Up pedal, A/D or arrows steer, F front brake, S/Down rear brake,
Shift pump, Space hop, C camera, P pause, R restart, H HUD, Esc quit.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ready,
    Riding,
    Paused,
}

struct Screen {
    window: Arc<Window>,
    surface: SurfaceSwapchainPresenter<'static>,
    hud: hud::Hud,
    presented: bool,
}

struct Player {
    backend: WgpuRenderDevice,
    film: FilmRenderer,
    screen: Option<Screen>,
    donors: Donors,
    moving: Mesh,
    ride: RideSession,
    view: View,
    hud: bool,
    sound: Option<foley::Foley>,
    controls: controls::Controls,
    mode: Mode,
    last: Instant,
    retry: presentation::Retry,
    smoke_frames: Option<u32>,
    failure: Option<String>,
}

impl Player {
    fn open(&mut self, events: &ActiveEventLoop) -> Result<(), String> {
        let mut attributes = Window::default_attributes()
            .with_title("Threadline  /  Rainslot Ravine")
            .with_inner_size(LogicalSize::new(1280., 720.));
        if self.smoke_frames.is_some() {
            // Keep the unattended check visible without taking keyboard focus.
            // Metal cannot acquire a drawable for a fully covered window.
            attributes = attributes
                .with_inner_size(LogicalSize::new(640., 360.))
                .with_active(false)
                .with_window_level(WindowLevel::AlwaysOnTop);
        }
        let window = Arc::new(
            events
                .create_window(attributes)
                .map_err(|e| e.to_string())?,
        );
        let device = self.backend.device().ok_or("missing GPU")?;
        let surface = self
            .backend
            .instance()
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let size = window.inner_size();
        let surface = SurfaceSwapchainPresenter::new(
            surface,
            self.backend.adapter().ok_or("missing adapter")?,
            device,
            size.width,
            size.height,
            true,
        );
        let hud = hud::Hud::new(device, surface.format(), self.film.final_view());
        window.request_redraw();
        self.screen = Some(Screen {
            window,
            surface,
            hud,
            presented: false,
        });
        Ok(())
    }

    fn change_mode(&mut self, mode: Mode) {
        self.mode = mode;
        self.controls = Default::default();
        self.last = Instant::now();
    }

    fn key(&mut self, key: KeyCode, down: bool) {
        use KeyCode::*;
        match key {
            KeyC if down => {
                self.view = if self.view == View::Chase {
                    View::Pov
                } else {
                    View::Chase
                }
            }
            KeyH if down => self.hud = !self.hud,
            KeyR if down => {
                self.ride.reset();
                self.change_mode(Mode::Ready);
            }
            KeyP if down && !self.ride.finished() => match self.mode {
                Mode::Riding => self.change_mode(Mode::Paused),
                Mode::Paused => self.change_mode(Mode::Riding),
                Mode::Ready => {}
            },
            _ => {
                if self.mode == Mode::Ready && down && matches!(key, KeyW | ArrowUp) {
                    self.change_mode(Mode::Riding);
                }
                if self.mode == Mode::Riding {
                    self.controls.key(key, down);
                }
            }
        }
    }

    fn redraw(&mut self) -> Result<(), String> {
        let Some(screen) = &mut self.screen else {
            return Ok(());
        };
        if self.smoke_frames == Some(0) {
            return Ok(());
        }
        let device = self.backend.device().ok_or("missing GPU")?;
        let target = match screen.surface.acquire_frame(device) {
            Ok(frame) => frame,
            Err(error) => {
                return self
                    .retry
                    .miss(Instant::now(), error, self.smoke_frames.is_some())
                    .map_err(|_| format!("Threadline presentation failed ({error})"));
            }
        };
        let queue = self.backend.queue().ok_or("missing GPU queue")?;
        let now = Instant::now();
        if self.mode == Mode::Riding && !self.ride.finished() {
            let delay = if self.smoke_frames.is_some() {
                Duration::from_millis(50)
            } else {
                now - self.last
            };
            self.controls.advance(delay, |input| self.ride.step(input));
            if let Some(sound) = &mut self.sound {
                sound.refill(&self.ride.bike);
            }
            if self.ride.finished() {
                println!("{}", self.ride.summary());
            }
        }
        self.last = now;
        let frame = self.ride.frame(self.view);
        self.donors.pose(&frame, &mut self.moving);
        let encoder = self.film.encode_frame(
            frame.camera,
            &self.moving,
            ride::FILM_START + self.ride.elapsed(),
        );
        screen.hud.submit(
            device,
            queue,
            &target.texture,
            encoder,
            hud::Instruments {
                ride: &self.ride,
                mode: self.mode,
                view: frame.view,
                speed: frame.speed,
                visible: self.hud,
            },
        );
        screen.window.pre_present_notify();
        screen.surface.present(queue, target);
        if !screen.presented {
            screen.presented = true;
            eprintln!(
                "Threadline first {:?} frame presented at {:?} physical pixels",
                frame.view,
                screen.window.inner_size()
            );
        }
        self.retry.presented();
        // Advance the smoke actions only after a successful presentation.
        if let Some(count) = &mut self.smoke_frames {
            *count -= 1;
            match *count {
                15 => self.key(KeyCode::KeyC, true),
                6 => self.key(KeyCode::KeyS, true),
                0 => {
                    device
                        .poll(wgpu::PollType::Wait {
                            submission_index: None,
                            timeout: Some(Duration::from_secs(6)),
                        })
                        .map_err(|e| e.to_string())?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn fail(&mut self, events: &ActiveEventLoop, error: String) {
        self.failure = Some(error);
        events.exit();
    }
}

impl ApplicationHandler for Player {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.screen.is_none()
            && let Err(error) = self.open(events)
        {
            self.fail(events, error);
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Focused(false)
                if self.smoke_frames.is_none() && self.mode == Mode::Riding =>
            {
                self.change_mode(Mode::Paused);
            }
            WindowEvent::KeyboardInput { event, .. } if !event.repeat => {
                if let PhysicalKey::Code(key) = event.physical_key {
                    if key == KeyCode::Escape && event.state.is_pressed() {
                        events.exit();
                    } else if self.smoke_frames.is_none() {
                        self.key(key, event.state.is_pressed());
                    }
                }
            }
            WindowEvent::Resized(size) => {
                if let Some(screen) = &mut self.screen
                    && let Some(device) = self.backend.device()
                {
                    screen.surface.resize(device, size.width, size.height);
                }
            }
            WindowEvent::Occluded(false) => self.retry.wake(),
            WindowEvent::RedrawRequested => {
                if self.retry.retry_at().is_some_and(|t| t > Instant::now()) {
                    return;
                }
                if let Err(error) = self.redraw() {
                    self.fail(events, error);
                } else if self.smoke_frames == Some(0) {
                    events.exit();
                }
                return;
            }
            _ => return,
        }
        if let Some(screen) = &self.screen {
            screen.window.request_redraw();
        }
    }

    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let Some(t) = self.retry.retry_at()
            && t > Instant::now()
        {
            events.set_control_flow(ControlFlow::WaitUntil(t));
            return;
        }
        events.set_control_flow(ControlFlow::Wait);
        if (self.mode == Mode::Riding && !self.ride.finished()
            || self.retry.retry_at().is_some()
            || self.smoke_frames.is_some())
            && let Some(screen) = &self.screen
        {
            screen.window.request_redraw();
        }
    }
}

pub fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let (mut bike, mut rider, mut load, mut save) = (None, None, None, None);
    let (mut oxide, mut smoke) = (false, false);
    let mut view = View::Chase;
    while let Some(option) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {option}"))
        };
        match option.as_str() {
            "--bike" => bike = Some(PathBuf::from(value()?)),
            "--rider" => rider = Some(PathBuf::from(value()?)),
            "--oxide" => oxide = true,
            "--oxide-load" => load = Some(PathBuf::from(value()?)),
            "--oxide-save" => save = Some(PathBuf::from(value()?)),
            "--smoke" => smoke = true,
            "--view" => {
                view = match value()?.as_str() {
                    "pov" => View::Pov,
                    "chase" => View::Chase,
                    other => return Err(format!("unknown ride camera {other:?}")),
                }
            }
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(format!("unknown play option {option:?}\n{HELP}")),
        }
    }
    let (Some(bike), Some(rider)) = (bike, rider) else {
        return Err(HELP.to_owned());
    };
    let donors = Donors::load(&bike, &rider)?;
    let mut ride = RideSession::new();
    if let Some(path) = load {
        ride.load_oxide(&path)?;
    } else if oxide || save.is_some() {
        ride.enable_oxide()?;
    }
    let backend = WgpuRenderDevice::new_or_fallback();
    let film = FilmRenderer::on_device(
        &backend,
        1280,
        720,
        &ride.world.mesh(),
        ride::ROUTE,
        donors.rider_albedo(),
        true,
    )?;
    let mut player = Player {
        backend,
        film,
        screen: None,
        donors,
        moving: Mesh::default(),
        ride,
        view,
        hud: true,
        sound: (!smoke)
            .then(|| foley::Foley::new(CpalAudioDriver::try_start_default_output(SAMPLE_RATE))),
        controls: Default::default(),
        mode: Mode::Ready,
        last: Instant::now(),
        retry: Default::default(),
        smoke_frames: smoke.then_some(30),
        failure: None,
    };
    if smoke {
        player.key(KeyCode::KeyW, true);
    }
    EventLoop::new()
        .map_err(|e| e.to_string())?
        .run_app(&mut player)
        .map_err(|e| e.to_string())?;
    if let Some(error) = player.failure {
        return Err(error);
    }
    if smoke {
        if player.smoke_frames != Some(0) || player.view == view || player.ride.elapsed() <= 0. {
            return Err("ride smoke ended before both cameras were presented".into());
        }
        println!(
            "Presented 30 frames in chase and POV. {}",
            player.ride.summary()
        );
    }
    if let Some(path) = save {
        player.ride.save_oxide(&path)?;
    }
    Ok(())
}
