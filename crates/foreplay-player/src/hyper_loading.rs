// SPDX-License-Identifier: MPL-2.0
//! Mirrors AHyperLoadingExampleActor::ShowMode (HyperLoadingExampleActor.cpp).
//! This is an interactive example. No fake asset progress is attributed to
//! actual map loads. Each presentation owns its clock and a separate visitor.
use super::*;
use bevy_math::Vec3;
use foreplay_player::hyper::loading::{Overview, Presentation};
use foreplay_player::hyper::session::JUMP;
#[path = "hyper_loading/panels.rs"]
mod panels;
#[path = "hyper_loading/scene.rs"]
mod scene;
pub(crate) use scene::compile;
use Presentation::*;
struct Room {
    mode: Option<Presentation>,
    visitor: Option<Campaign>,
    clock: u32,
    partial: f64,
    reduced: bool,
    orbit: [f32; 2],
    manual: bool,
    radius: f32,
    drag: bool,
    selection: usize,
    hover: Option<usize>,
    last: Option<[f32; 2]>,
    menu: Vec<Rect>,
}
impl Room {
    fn start(
        mode: Option<Presentation>,
        visitor: Option<Campaign>,
        selection: usize,
        reduced: bool,
    ) -> Self {
        Self {
            mode,
            visitor,
            clock: 0,
            partial: 0.,
            reduced,
            orbit: [0., -5.],
            manual: false,
            radius: 4.8,
            drag: false,
            selection,
            hover: None,
            last: None,
            menu: Vec::new(),
        }
    }
    fn time(&self) -> f32 {
        self.clock as f32 / 120.
    }
    fn camera(&self, d: &Overview) -> (Vec3, Vec3, Vec3, f32) {
        let facing = |v: Vec3| v.cross(Vec3::Y).normalize_or(Vec3::X);
        if let Some(game) = &self.visitor {
            let (eye, look) = d.interactive_camera(game);
            let f = (look - eye).normalize_or(Vec3::NEG_Z);
            return (eye, f, facing(f), d.interactive_fov);
        }
        if self.mode == Some(Model) {
            let (s, c) = self.orbit[0].to_radians().sin_cos();
            let (a, b) = self.orbit[1].to_radians().sin_cos();
            let forward = Vec3::new(s * b, a, -c * b);
            return (-forward * self.radius, forward, Vec3::new(c, 0., s), 55.);
        }
        let mut eye = d.eye;
        let focus = eye + 5.6 * d.forward;
        if self.mode == Some(Cinematic) && !self.reduced {
            let s = std::f32::consts::TAU * self.time() / 20.;
            eye.x += s.sin() * 1.6;
            eye.y += (1. - s.cos()) * 0.55;
            eye.z += (s * 0.5).sin() * 1.7;
        } else if self.mode == Some(Artwork) {
            eye = Vec3::new(3.4, 1.54, 7.4);
        }
        let f = (focus - eye).normalize();
        (eye, f, facing(f), d.fov)
    }
    fn orbit(&mut self, delta: [f32; 2]) {
        if delta.iter().all(|v| v.is_finite()) {
            self.manual = true;
            self.orbit[0] = (self.orbit[0] - delta[0] * 0.25).rem_euclid(360.);
            self.orbit[1] = (self.orbit[1] + delta[1] * 0.25).rem_euclid(360.);
        }
    }
    fn zoom(&mut self, delta: f32) {
        if delta.is_finite() && self.mode == Some(Model) {
            self.manual = true;
            let min = Vec3::new(1.45, 1.5, 1.45).length() * 1.2;
            self.radius = (self.radius * 0.85_f32.powf(delta)).clamp(min, 30.);
        }
    }
}
pub(super) struct Preview {
    room: Room,
    definition: Overview,
    stage: scene::Stage,
    keys: Keys,
}
impl Preview {
    fn open(view: &View, target: u32) -> Result<Self, String> {
        if target != 14008 {
            return Err("Unknown loading overview".into());
        }
        let archive = &view.config.archive;
        let definition = Overview::load(archive)?;
        let menu = Campaign::open(archive, &view.project, target, None)?;
        let (d, _, _) = &view.scene_device;
        let stage = scene::Stage::new(d, &view.renderer.bank, &menu)?;
        let mut keys = Keys::load(archive)?;
        keys.configure(&view.prefs.live.keys)?;
        keys.settings(&view.prefs.live.options);
        Ok(Self {
            definition,
            room: Room::start(None, None, 0, false),
            stage,
            keys,
        })
    }
    fn enter(
        &mut self,
        index: usize,
        device: &(Device, Queue, TextureFormat),
        p: &Project,
        config: &Options,
    ) -> Result<(), String> {
        let mode = Presentation::ALL[index];
        let visitor = if mode == Interactive {
            let game = Campaign::open(&config.archive, p, self.definition.interactive_map, None)?;
            self.stage.actor(device, config)?;
            Some(game)
        } else {
            None
        };
        self.keys.clear();
        self.room = Room::start(Some(mode), visitor, index, self.room.reduced);
        Ok(())
    }
    fn return_to_menu(&mut self) {
        self.keys.clear();
        self.room = Room::start(None, None, self.room.selection, self.room.reduced);
    }
    pub(super) fn step(&mut self, dt: f64) -> Result<(), String> {
        self.room.partial += (dt * 120.).clamp(0., 12.);
        while self.room.partial >= 1. {
            self.room.partial -= 1.;
            self.room.clock = self.room.clock.wrapping_add(1);
            if self.room.mode.is_some()
                && self.room.clock >= (self.definition.duration * 120.) as u32
            {
                self.return_to_menu();
                break;
            }
            if let Some(game) = &mut self.room.visitor {
                let cmd = self.keys.step(false)?;
                game.step(Command {
                    look: cmd.look,
                    movement: cmd.movement,
                    buttons: cmd.buttons & JUMP,
                    ..Default::default()
                })?;
            } else if self.room.mode == Some(Model)
                && !self.room.manual
                && !self.room.reduced
                && !self.room.drag
            {
                self.room.orbit[0] -= 18.8 / 120.;
            }
        }
        Ok(())
    }
    pub(super) fn clear(&mut self) {
        self.keys.clear();
        self.room.drag = false;
        self.room.last = None;
        self.room.hover = None;
    }
    pub(super) fn cursor(&mut self, xy: [f32; 2], size: [u32; 2]) {
        if !xy.iter().all(|v| v.is_finite()) {
            return;
        }
        let scale = hyper_draw::scale(size);
        if let Some(last) = self.room.last.replace(xy)
            && self.room.drag
        {
            let delta = [xy[0] - last[0], xy[1] - last[1]];
            match self.room.mode {
                Some(Model) => self.room.orbit(delta),
                Some(Interactive) => self.keys.mouse(delta),
                _ => {}
            }
        }
        if self.room.mode.is_none() {
            let p = pos2(xy[0] / scale, xy[1] / scale);
            self.room.hover = self.room.menu.iter().position(|r| r.contains(p));
            if let Some(i) = self.room.hover {
                self.room.selection = i
            }
        }
    }
    pub(super) fn scroll(&mut self, d: f32) {
        self.room.zoom(d)
    }
    pub(super) fn draw(
        &mut self,
        renderer: &mut Renderer,
        game: &Campaign,
        d: &Device,
        q: &Queue,
        t: &Texture,
    ) -> Result<(), String> {
        self.stage.draw(d, q, t, &self.room, &self.definition)?;
        let screen = t.create_view(&Default::default());
        let encoder = d.create_command_encoder(&Default::default());
        renderer.overlay(
            d,
            q,
            t,
            screen,
            encoder,
            game,
            self.room.time() as f64,
            true,
            false,
            |ui| {
                panels::paint(ui, &mut self.room, &self.definition);
            },
        )
    }
}
impl View {
    pub(super) fn check_loading(&mut self) {
        let Some(target) = self.game.play.loading_request() else {
            self.entered_loading = false;
            return;
        };
        if self.entered_loading || self.tour.is_some() {
            return;
        }
        self.entered_loading = true;
        if self.renderer.link.connected() {
            return;
        }
        match Preview::open(self, target) {
            Ok(preview) => {
                self.switch(Page::Game);
                self.preview = Some(preview);
                self.cursor = None;
            }
            Err(message) => self.tell(format!("Loading example unavailable   /   {message}")),
        }
    }
    pub(super) fn preview_input(&mut self, k: KeyCode, down: bool) -> Result<(), String> {
        use KeyCode::*;
        let Some(p) = &mut self.preview else {
            return Ok(());
        };
        if !down {
            p.keys.key(k, false);
            return Ok(());
        }
        if k == F1 {
            p.room.reduced = !p.room.reduced;
            return Ok(());
        }
        if matches!(k, Escape | Backspace) {
            if p.room.mode.is_some() {
                p.return_to_menu()
            } else {
                self.preview = None;
                self.switch(Page::Game);
                self.cursor = None;
            }
            return Ok(());
        }
        if let Some(mode) = p.room.mode {
            match mode {
                Interactive => p.keys.key(k, true),
                Model => match k {
                    ArrowLeft => p.room.orbit([-45., 0.]),
                    ArrowRight => p.room.orbit([45., 0.]),
                    ArrowUp => p.room.orbit([0., 45.]),
                    ArrowDown => p.room.orbit([0., -45.]),
                    Minus | NumpadSubtract => p.room.zoom(-1.),
                    Equal | NumpadAdd => p.room.zoom(1.),
                    Home => {
                        p.room.orbit = [0., -5.];
                        p.room.manual = false;
                        p.room.radius = 4.8;
                    }
                    _ => {}
                },
                _ => {}
            }
            return Ok(());
        }
        let i = &mut p.room.selection;
        let index = match k {
            ArrowUp | ArrowLeft => {
                *i = (*i + 4) % 5;
                return Ok(());
            }
            ArrowDown | ArrowRight | Tab => {
                *i = (*i + 1) % 5;
                return Ok(());
            }
            Enter | NumpadEnter | Space => *i,
            Digit1 => 0,
            Digit2 => 1,
            Digit3 => 2,
            Digit4 => 3,
            Digit5 => 4,
            _ => return Ok(()),
        };
        p.enter(index, &self.scene_device, &self.project, &self.config)
    }
    pub(super) fn preview_click(&mut self, right: bool, down: bool) -> Result<(), String> {
        let Some(p) = &mut self.preview else {
            return Ok(());
        };
        if p.room.mode.is_none()
            && !right
            && down
            && let Some(i) = p.room.hover
        {
            p.enter(i, &self.scene_device, &self.project, &self.config)?;
        } else if matches!(p.room.mode, Some(Interactive | Model)) {
            p.room.drag = down;
        } else if right && down {
            self.preview_input(KeyCode::Escape, true)?;
        }
        Ok(())
    }
}
pub(super) fn gallery(
    view: &mut View,
    snap: &mut impl FnMut(&mut View, &str) -> Result<(), String>,
) -> Result<(), String> {
    use KeyCode::*;
    let baseline = (
        view.game.tick,
        view.game.digest(),
        view.game.player.position,
    );
    if view.preview.is_none() {
        return Err("Overview was not triggered".into());
    }
    snap(view, "styles")?;
    let advance = |v: &mut View, ticks| -> Result<(), String> {
        for _ in 0..ticks {
            v.simulate(1. / 120.)?
        }
        Ok(())
    };
    for (i, name) in ["film", "visitor", "minimal", "artwork", "prism"]
        .into_iter()
        .enumerate()
    {
        if i != 0 {
            view.input(ArrowDown, true)?;
        }
        view.input(Enter, true)?;
        if view.preview.as_ref().and_then(|p| p.room.mode) != Some(Presentation::ALL[i]) {
            return Err(format!("Wrong style {name}"));
        }
        advance(view, 96)?;
        snap(view, name)?;
        if name == "film" {
            advance(view, 900)?;
            snap(view, "second-tip")?;
            advance(view, 1403)?;
            if view.preview.as_ref().and_then(|p| p.room.mode) != Some(Cinematic) {
                return Err("Early return".into());
            }
            advance(view, 1)?;
        } else {
            if name == "visitor" {
                let start = view
                    .preview
                    .as_ref()
                    .unwrap()
                    .room
                    .visitor
                    .as_ref()
                    .unwrap()
                    .player
                    .position;
                view.input(KeyW, true)?;
                advance(view, 150)?;
                view.input(Space, true)?;
                advance(view, 30)?;
                view.input(KeyW, false)?;
                view.input(Space, false)?;
                let guest = view
                    .preview
                    .as_ref()
                    .unwrap()
                    .room
                    .visitor
                    .as_ref()
                    .unwrap();
                if guest.tick != 276
                    || guest.player.position.distance(start) < 4.
                    || guest.player.position.y < start.y + 0.3
                {
                    return Err(format!(
                        "Visitor movement failed {:?}",
                        guest.player.position
                    ));
                }
                snap(view, "visit-jump")?;
            } else if name == "prism" {
                view.cursor([600., 260.], [1280, 720]);
                view.click(false, true)?;
                view.cursor([852., 418.], [1280, 720]);
                view.click(false, false)?;
                view.scroll(-1.);
                advance(view, 24)?;
                snap(view, "turntable")?;
            }
            view.input(Escape, true)?;
        }
        if !view
            .preview
            .as_ref()
            .is_some_and(|p| p.room.mode.is_none() && p.room.visitor.is_none())
        {
            return Err(format!("No clean return from {name}"));
        }
    }
    view.input(Escape, true)?;
    if view.preview.is_some()
        || view.page != Page::Game
        || baseline
            != (
                view.game.tick,
                view.game.digest(),
                view.game.player.position,
            )
    {
        return Err("Loading example changed the campaign".into());
    }
    Ok(())
}
