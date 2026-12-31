// SPDX-License-Identifier: MPL-2.0
//! The tool: pick something, paint it on the map, change it while you look.
//!
//! It knows nothing about windows. [`Tool::frame`] takes egui input and paints into a texture, for
//! a window or a test; [`Tool::show`] lays it out inside an interface that is there already, such
//! as an editor pane.

mod camera;
mod hand;
mod panel;
pub mod shelf;
mod work;

pub use camera::Look;
pub use work::Saved;

use crate::look::{Daylight, Marks, PICTURE, Painter, Ring, Shot};
use crate::map::{Extent, Map, Start};
use crate::world::{Near, World};
use bevy_math::{Vec2, Vec3};
use egui::{Color32, RichText};
use foreplay_bouquet::{Family, Ground, Patch, PatchId, Plan, Shelf, SlotKey, Why};
use foreplay_tessera_scatter::ScatterError;
use std::path::PathBuf;
use std::sync::Arc;
use work::Worker;

pub(crate) const PINK: Color32 = Color32::from_rgb(255, 62, 165);
pub(crate) const INK: Color32 = Color32::from_rgb(17, 15, 22);
pub(crate) const PLUM: Color32 = Color32::from_rgb(38, 32, 48);
pub(crate) const PALE: Color32 = Color32::from_rgb(236, 230, 242);
pub(crate) const DIM: Color32 = Color32::from_rgb(158, 148, 170);

/// What the pointer does on the map.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Mode {
    /// Choose things and move them.
    #[default]
    Hand,
    Paint,
    Line,
    Spot,
    /// Rub out.
    Rubber,
}

/// Whether the panel changes the whole patch or the one thing that was clicked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scope {
    #[default]
    All,
    One,
}

/// Everything undo brings back.
#[derive(Clone, Debug)]
struct Step {
    plan: Plan,
    place: (Start, u64, Extent),
    map: Arc<Map>,
}

/// The graphics card and egui's painter on it.
#[derive(Debug, Clone, Copy)]
pub struct Card<'a> {
    pub dev: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
}

struct Screen {
    paint: egui_wgpu::Renderer,
    format: wgpu::TextureFormat,
}

/// The placing tool.
pub struct Tool {
    shelf: Arc<Shelf>,
    worker: Worker,
    pub plan: Plan,
    place: (Start, u64, Extent),
    map: Arc<Map>,
    /// The next map, while its land is being made.
    making: Option<work::Making>,
    /// The step of the viewer that was asked for last, and how far things grow.
    near: Option<Near>,
    /// On a large map: how far around things grow, 1 is usual.
    pub far: f32,
    /// How large the next new map is.
    extent: Extent,
    /// Tint the ground that means something.
    pub show_areas: bool,
    /// Ground that was tinted last: its middle and its width.
    tinted: Option<(Vec2, f32)>,
    /// A formula while it is typed: which rule of which patch.
    writing: Option<(PatchId, usize, String)>,
    /// The text field that changed something last, so that typing a word is one step to undo.
    typing: Option<egui::Id>,
    /// What the worker made of the plan last.
    world: World,
    undo: Vec<Step>,
    redo: Vec<Step>,
    /// The control whose drag the last step belongs to, so that one drag is one step.
    dragging: Option<egui::Id>,
    /// The patch whose slider is held.
    held: Option<PatchId>,
    pub mode: Mode,
    /// The kind on the brush.
    pub picked: Option<String>,
    pub chosen: Option<PatchId>,
    /// The thing that was clicked last in the chosen patch.
    one: Option<SlotKey>,
    pub scope: Scope,
    pub brush: f32,
    pull: Option<hand::Pull>,
    pub look: Look,
    pub hour: f32,
    /// Let wind and water move all the time.
    pub alive: bool,
    /// Leaves the picture of the map as it is, for tests that only click.
    pub blind: bool,
    seconds: f32,
    ring: Ring,
    marks: Marks,
    /// A patch that came up empty, and why.
    bare: Option<(PatchId, Why)>,
    message: String,
    typed: String,
    family: Option<Family>,
    /// Open while another kind is chosen for this place in the mix.
    choosing: Option<shelf::Choosing>,
    cards: Option<shelf::Cards>,
    /// Where Save writes.
    pub file: PathBuf,
    painter: Painter,
    picture: Option<egui::TextureId>,
    size: (u32, u32),
    fresh: bool,
    still: u32,
    ctx: egui::Context,
    screen: Option<Screen>,
    /// Every word and control on the screen and its middle, kept up to date when there is a list
    /// here. For tests that press buttons by name.
    pub seen: Option<Vec<(String, egui::Pos2)>>,
    named: Vec<(String, egui::Pos2)>,
}

impl std::fmt::Debug for Tool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tool").field("mode", &self.mode).field("picked", &self.picked).field("chosen", &self.chosen).finish_non_exhaustive()
    }
}

/// The looks of the whole interface.
pub fn dress(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.global_style_mut(clothes);
}

/// The look of the tool. A host with a look of its own puts it on the pane alone, with
/// `clothes(ui.style_mut())`.
pub fn clothes(s: &mut egui::Style) {
    s.spacing.item_spacing = egui::vec2(8.0, 7.0);
    s.spacing.button_padding = egui::vec2(11.0, 6.0);
    s.spacing.slider_width = 196.0;
    let v = &mut s.visuals;
    v.panel_fill = INK;
    v.window_fill = INK;
    v.override_text_color = Some(PALE);
    v.selection.bg_fill = PINK.gamma_multiply(0.55);
    v.selection.stroke.color = PALE;
    v.slider_trailing_fill = true;
    let round = egui::CornerRadius::same(9);
    for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
        w.corner_radius = round;
    }
    v.widgets.inactive.weak_bg_fill = PLUM;
    v.widgets.inactive.bg_fill = PLUM;
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(64, 48, 78);
    v.widgets.active.weak_bg_fill = PINK.gamma_multiply(0.6);
}

pub(crate) fn small(text: impl Into<String>) -> RichText {
    RichText::new(text).size(11.5).color(DIM)
}

fn read(s: &egui::Shape, out: &mut Vec<(String, egui::Pos2)>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|s| read(s, out)),
        egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.pos + t.galley.rect.center().to_vec2())),
        _ => {}
    }
}

impl Tool {
    /// The tool on a fresh map.
    ///
    /// # Errors
    /// When the land cannot be grown or the graphics card cannot draw.
    pub fn new(dev: &wgpu::Device, shelf: Shelf, start: Start, seed: u64) -> Result<Self, String> {
        Self::sized(dev, shelf, start, seed, Extent::Garden)
    }

    /// The tool on a fresh map of this size. A large one takes a minute.
    ///
    /// # Errors
    /// When the land cannot be grown or the graphics card cannot draw.
    pub fn sized(dev: &wgpu::Device, shelf: Shelf, start: Start, seed: u64, extent: Extent) -> Result<Self, String> {
        let map = Map::grow(start, seed, extent.size_m(), extent.side())?;
        Self::with_map(dev, shelf, (start, seed, extent), map).map_err(|e| e.to_string())
    }

    /// The tool on a map that is there already, such as the level of a game.
    ///
    /// # Errors
    /// When the graphics card cannot draw.
    pub fn with_map(dev: &wgpu::Device, shelf: Shelf, place: (Start, u64, Extent), map: Map) -> Result<Self, ScatterError> {
        let map = Arc::new(map);
        let ctx = egui::Context::default();
        dress(&ctx);
        Ok(Self {
            worker: Worker::new(shelf.clone()),
            shelf: Arc::new(shelf),
            plan: Plan::default(),
            place,
            look: Look::over(&map),
            world: World::bare(map.clone()),
            map,
            making: None,
            near: None,
            far: 1.0,
            extent: place.2,
            show_areas: true,
            tinted: None,
            writing: None,
            typing: None,
            undo: Vec::new(),
            redo: Vec::new(),
            dragging: None,
            held: None,
            mode: Mode::Hand,
            picked: None,
            chosen: None,
            one: None,
            scope: Scope::All,
            brush: 5.0,
            pull: None,
            hour: 10.0,
            alive: false,
            blind: false,
            seconds: 3.0,
            ring: Ring::None,
            marks: Marks::default(),
            bare: None,
            message: String::new(),
            typed: String::new(),
            family: None,
            choosing: None,
            cards: None,
            file: PathBuf::from("my-world.florist.json"),
            painter: Painter::new(dev)?,
            picture: None,
            size: (0, 0),
            fresh: true,
            still: 0,
            ctx,
            screen: None,
            seen: None,
            named: Vec::new(),
        })
    }

    /// The egui context of [`Self::frame`], for a window that turns its events into egui's.
    #[must_use]
    pub const fn egui(&self) -> &egui::Context {
        &self.ctx
    }

    /// What stands on the map now.
    #[must_use]
    pub const fn world(&self) -> &World {
        &self.world
    }

    /// Whether something is still growing.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.worker.busy() || self.making.is_some()
    }

    /// Where things grow on a map too large to grow all of it.
    fn viewer(&self) -> Option<Near> {
        (self.map.size_m() > 400.0).then(|| Near { at: Vec2::new(self.look.at.x, self.look.at.z), far: self.far })
    }

    /// Lets things grow where one has come to.
    fn follow(&mut self) {
        let step = |n: &Near| (n.step(), n.far.to_bits());
        let now = self.viewer();
        if now.as_ref().map(step) != self.near.as_ref().map(step) && !self.worker.busy() {
            self.grow_on();
        }
    }

    /// Puts a copy of now on the undo pile. One drag of a control makes one step.
    fn remember(&mut self) {
        self.undo.push(Step { plan: self.plan.clone(), place: self.place, map: self.map.clone() });
        if self.undo.len() > 200 {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.message.clear();
    }

    /// Hands the plan to the worker.
    fn regrow(&mut self) {
        self.grow_on();
        self.still = 0;
    }

    fn grow_on(&mut self) {
        self.near = self.viewer();
        self.worker.ask(self.plan.clone(), self.map.clone(), self.held, self.near);
    }

    fn step(&mut self, back: bool) {
        let (from, to) = if back { (&mut self.undo, &mut self.redo) } else { (&mut self.redo, &mut self.undo) };
        let Some(s) = from.pop() else { return };
        to.push(Step { plan: std::mem::replace(&mut self.plan, s.plan), place: std::mem::replace(&mut self.place, s.place), map: std::mem::replace(&mut self.map, s.map) });
        if self.chosen.is_some_and(|c| self.plan.get(c).is_none()) {
            self.choose(None, None);
        }
        self.regrow();
    }

    fn choose(&mut self, patch: Option<PatchId>, one: Option<SlotKey>) {
        self.still = 0;
        if patch != self.chosen {
            self.scope = Scope::All;
        }
        (self.chosen, self.one) = (patch, one);
        if one.is_none() {
            self.scope = Scope::All;
        }
    }

    fn chosen_patch(&self) -> Option<&Patch> {
        self.plan.get(self.chosen?)
    }

    /// Takes over what the worker has ready.
    fn take_over(&mut self) {
        let Some(w) = self.worker.take() else { return };
        self.world = w;
        self.fresh = true;
        self.tinted = None;
        self.still = 0;
        if self.bare.is_some_and(|b| self.plan.get(b.0).is_none()) {
            self.bare = None;
        }
    }

    /// Looks at the patch that was drawn last: when it is empty, says why.
    fn check_bare(&mut self) {
        if self.worker.busy() || self.pull.is_some() {
            return;
        }
        let Some(id) = self.chosen else { return self.bare = None };
        let (Some(p), Some(done)) = (self.plan.get(id), self.world.get(id)) else { return self.bare = None };
        // an area is meant to be empty, and on a large map it may only be too far away
        let area = p.mix.iter().all(|m| self.shelf.get(&m.kind).is_some_and(|k| k.card().family == Family::Areas));
        let mid = Vec2::new(self.look.at.x, self.look.at.z);
        let away = done.partly && !hand::samples(&p.shape).iter().any(|s| s.distance(mid) < 50.0);
        if !done.stands().is_empty() || !done.trouble.is_empty() || p.hidden || area || away {
            return self.bare = None;
        }
        if self.bare.is_some_and(|b| b.0 == id) {
            return;
        }
        // the reason that holds at most of the places that were drawn
        let mut all: Vec<(Why, usize)> = Vec::new();
        for at in hand::samples(&p.shape) {
            if let Some(w) = self.world.why(&self.plan, &self.shelf, id, at).filter(|w| *w != Why::Outside) {
                match all.iter_mut().find(|a| a.0 == w) {
                    Some(a) => a.1 += 1,
                    None => all.push((w, 1)),
                }
            }
        }
        self.bare = all.into_iter().max_by_key(|a| a.1).map(|a| (id, a.0));
    }

    /// Lays out the interface, does what it asks for and paints everything into `out`, `size`
    /// pixels large. Returns egui's output, for the pointer, the clipboard and how soon to call
    /// again.
    pub fn frame(&mut self, card: Card<'_>, input: egui::RawInput, size: (u32, u32), out: &wgpu::TextureView, format: wgpu::TextureFormat) -> egui::FullOutput {
        let Card { dev, queue } = card;
        if self.screen.as_ref().is_none_or(|s| s.format != format) {
            self.screen = Some(Screen { paint: egui_wgpu::Renderer::new(dev, format, egui_wgpu::RendererOptions::default()), format });
            self.picture = None;
        }
        let Some(mut screen) = self.screen.take() else { unreachable!("made above") };
        let ctx = self.ctx.clone();
        let mut full = ctx.run_ui(input, |ui| self.show(ui, card, &mut screen.paint));
        // what changed after the layout still has to reach the window
        if self.restless() && let Some(v) = full.viewport_output.get_mut(&egui::ViewportId::ROOT) {
            v.repaint_delay = v.repaint_delay.min(std::time::Duration::from_millis(if self.still < 14 { 0 } else { 30 }));
        }
        if let Some(seen) = &mut self.seen {
            seen.clear();
            seen.append(&mut self.named);
            full.shapes.iter().for_each(|c| read(&c.shape, seen));
        }
        let s = &mut screen;
        let what = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: full.pixels_per_point };
        for (id, set) in &full.textures_delta.set {
            for one in set {
                s.paint.update_texture(dev, queue, *id, one);
            }
        }
        let jobs = ctx.tessellate(std::mem::take(&mut full.shapes), full.pixels_per_point);
        let mut enc = dev.create_command_encoder(&Default::default());
        let more = s.paint.update_buffers(dev, queue, &mut enc, &jobs, &what);
        {
            let mut pass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("florist"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: out, depth_slice: None, resolve_target: None, ops: Default::default() })],
                    ..Default::default()
                })
                .forget_lifetime();
            s.paint.render(&mut pass, &jobs, &what);
        }
        queue.submit(more.into_iter().chain([enc.finish()]));
        for id in &full.textures_delta.free {
            s.paint.free_texture(id);
        }
        self.screen = Some(screen);
        full
    }

    /// Whether the picture is not finished.
    fn restless(&self) -> bool {
        self.still < 14 || self.alive || self.busy()
    }

    /// Lays the tool out in `ui`. `paint` is the renderer that will draw that interface.
    pub fn show(&mut self, ui: &mut egui::Ui, card: Card<'_>, paint: &mut egui_wgpu::Renderer) {
        self.named.clear();
        self.arrive();
        self.take_over();
        let before = (self.look, self.ring, self.marks, self.hour, self.chosen);
        self.lay_out(ui);
        if !ui.input(|i| i.pointer.any_down()) {
            self.dragging = None;
            if self.held.take().is_some() {
                self.regrow();
            }
        }
        self.check_bare();
        self.follow();
        let same = before == (self.look, self.ring, self.marks, self.hour, self.chosen);
        self.still = if same { self.still.saturating_add(1) } else { 0 };
        self.paint(card, paint, ui.input(|i| i.stable_dt).min(0.1));
        if self.restless() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(if self.still < 14 { 0 } else { 30 }));
        }
    }

    fn paint(&mut self, Card { dev, queue }: Card<'_>, paint: &mut egui_wgpu::Renderer, dt: f32) {
        // a moving picture is drawn plain; a still one gets four points a pixel
        let samples = if self.still >= 12 && !self.alive { 2 } else { 1 };
        if self.blind || self.still != 0 && self.still != 12 && !self.fresh && !self.alive {
            return;
        }
        if self.alive {
            self.seconds += dt;
        }
        let mut wrong = None;
        if std::mem::take(&mut self.fresh) {
            wrong = self.painter.set_world(dev, queue, &self.world, self.chosen).err();
        }
        // a patch all over the map has no edge to show
        let [lo, hi] = self.map.bounds().map(Vec2::from);
        let edged = |p: &&Patch| self.scope == Scope::All && p.shape.bounds().is_none_or(|[a, b]| a.cmpgt(lo).any() || b.cmplt(hi).any());
        let edge = self.plan.get(self.chosen.unwrap_or(0)).filter(edged).map(|p| (&p.shape, p.rules.wider));
        self.painter.set_edge(queue, edge);
        // about as much ground as one sees well
        let want = (Vec2::new(self.look.at.x, self.look.at.z), (self.look.away * 6.0).clamp(120.0, self.map.size_m().max(120.0)));
        let far = self.tinted.is_none_or(|t| t.0.distance(want.0) > t.1 * 0.1 || (t.1 / want.1 - 1.0).abs() > 0.2);
        if far {
            self.painter.set_areas(queue, self.show_areas.then_some((&*self.world.areas, want.0, want.1)));
            self.tinted = Some(want);
        }
        self.painter.set_marks(queue, self.marks);
        let shot = Shot {
            size: (self.size.0.max(1), self.size.1.max(1)),
            samples,
            eye: self.look.eye(),
            day: Daylight::at(self.hour),
            ring: self.ring,
            seconds: self.seconds,
        };
        match self.painter.draw(dev, queue, &self.world, &shot) {
            Ok(t) => {
                let v = t.create_view(&wgpu::TextureViewDescriptor { format: Some(PICTURE), ..Default::default() });
                match self.picture {
                    Some(id) => paint.update_egui_texture_from_wgpu_texture(dev, &v, wgpu::FilterMode::Linear, id),
                    None => self.picture = Some(paint.register_native_texture(dev, &v, wgpu::FilterMode::Linear)),
                }
            }
            Err(e) => wrong = Some(e),
        }
        if let Some(e) = wrong {
            self.message = format!("The picture could not follow: {e}.");
        }
    }

    fn lay_out(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("shelf").exact_size(286.0).resizable(false).show(ui, |ui| self.shelf_panel(ui));
        egui::Panel::bottom("tools").exact_size(62.0).show(ui, |ui| self.bar(ui));
        if self.chosen_patch().is_some() {
            egui::Panel::right("patch").exact_size(286.0).resizable(false).show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| self.patch_panel(ui));
            });
        }
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(INK)).show(ui, |ui| self.scene(ui));
        let typing = ui.ctx().egui_wants_keyboard_input();
        ui.input_mut(|i| {
            use egui::{Key, KeyboardShortcut, Modifiers};
            if i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z)) {
                self.step(false);
            }
            if i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::Z)) {
                self.step(true);
            }
            if i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::S)) {
                self.save();
            }
            if typing {
                return;
            }
            if i.key_pressed(Key::Escape) {
                self.mode = Mode::Hand;
                self.choosing = None;
                self.choose(None, None);
            }
            if i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace) {
                self.remove();
            }
        });
    }

    /// Takes away the thing or the patch that is chosen.
    fn remove(&mut self) {
        let Some(id) = self.chosen else { return };
        self.remember();
        match (self.scope, self.one) {
            (Scope::One, Some(key)) => {
                if let Some(p) = self.plan.get_mut(id) {
                    p.edits.entry(key).or_default().gone = true;
                }
                self.choose(Some(id), None);
            }
            _ => {
                self.plan.patches.retain(|p| p.id != id);
                self.choose(None, None);
            }
        }
        self.regrow();
    }

    /// Where a line of sight through a point of the picture first meets a thing or the ground.
    fn aim(&self, at: Vec2, aspect: f32) -> (Option<Vec3>, Option<(PatchId, SlotKey)>) {
        let eye = self.look.eye();
        let way = eye.ray(at, aspect);
        let ground = self.world.map.hit(eye.at, way);
        let far = ground.map_or(f32::INFINITY, |g| g.distance(eye.at) + 0.6);
        let locked = |id: PatchId| self.plan.get(id).is_none_or(|p| p.locked);
        let thing = self.world.pick(eye.at, way).filter(|t| t.2 < far && !locked(t.0));
        (ground, thing.map(|t| (t.0, t.1.key)))
    }

    fn name(&mut self, what: impl Into<String>, at: egui::Pos2) {
        if self.seen.is_some() {
            self.named.push((what.into(), at));
        }
    }
}
