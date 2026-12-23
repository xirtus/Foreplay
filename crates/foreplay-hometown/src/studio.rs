// SPDX-License-Identifier: MPL-2.0
//! The building studio: a picture of the building you click on, the controls that fit what you
//! clicked, and the disasters.
//!
//! It knows nothing about windows. Feed it egui input and a texture to paint into, from a window,
//! an editor pane or a test: [`Studio::frame`].

use crate::edit::{Control, ControlKind, Edit, Project, Target, pick};
use crate::layout::Brief;
use crate::model::Building;
use crate::parts::{Frame, Part, PartKind};
use crate::render::disaster::{Cause, Disaster, STEP, tinder};
use crate::render::{Daylight, Eye, Painter, State, dressed};
use bevy_math::{Vec2, Vec3};
use egui::{Color32, RichText, Sense};
use foreplay_tessera_scatter::{ScatterError, ScatterPrototype};
use std::collections::HashMap;

/// What is left out of the picture so that you can see in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cut {
    #[default]
    Nothing,
    /// The street wall.
    Front,
    /// Everything above eye height on this floor.
    Above(usize),
}

impl Cut {
    /// Whether a part is left out.
    #[must_use]
    pub fn hides(self, b: &Building, p: &Part) -> bool {
        match self {
            Self::Nothing => false,
            Self::Front => {
                let y = b.extent().0[1] as f32 + 0.6;
                p.center.y - p.reach().y < y && !matches!(p.kind, PartKind::Slab | PartKind::Foundation | PartKind::Item | PartKind::Beam)
            }
            Self::Above(s) => {
                let Some(st) = b.storeys.get(s) else { return false };
                p.center.z + p.reach().z > (st.elevation + st.height * 0.72) as f32
            }
        }
    }
}

/// The camera: around a point, or standing in a room.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// What it turns around, or where the eye is when walking.
    pub at: Vec3,
    pub yaw: f32,
    /// Up is positive.
    pub pitch: f32,
    pub away: f32,
    pub walking: bool,
}

impl Look {
    #[must_use]
    pub fn way(&self) -> Vec3 {
        let (s, c) = self.pitch.sin_cos();
        Vec3::new(self.yaw.sin() * c, self.yaw.cos() * c, s)
    }

    #[must_use]
    pub fn eye(&self) -> Eye {
        if self.walking {
            Eye { at: self.at, target: self.at + self.way(), fov: 68.0 }
        } else {
            Eye { at: self.at - self.way() * self.away, target: self.at, fov: 40.0 }
        }
    }

    /// The direction through a point of the picture, -1 to 1 rightwards and upwards.
    #[must_use]
    pub fn ray(&self, p: Vec2, aspect: f32) -> Vec3 {
        let f = self.way();
        let right = f.cross(Vec3::Z).normalize_or(Vec3::X);
        let up = right.cross(f);
        let t = (self.eye().fov.to_radians() * 0.5).tan();
        (f + right * (p.x * t * aspect) + up * (p.y * t)).normalize()
    }
}

struct Screen {
    paint: egui_wgpu::Renderer,
    format: wgpu::TextureFormat,
    picture: egui::TextureId,
}

/// What the controls asked for; carried out after the interface is laid out.
#[derive(Clone, Debug)]
enum Wish {
    Select(Target, Vec<Target>),
    Turn(String, f64),
    Undo,
    Redo,
    Cut(Cut),
    LookInside,
    WalkIn,
    StepBack,
    Strike(Cause),
    PutBack,
}

/// A building being designed on screen.
pub struct Studio {
    pub project: Project,
    pub look: Look,
    pub cut: Cut,
    pub day: Daylight,
    /// What is selected, and the larger things it is part of.
    pub chosen: Option<Target>,
    ladder: Vec<Target>,
    frame: Frame,
    /// Shapes the frame's parts have of their own, until the painter has them.
    shapes: Option<Vec<ScatterPrototype>>,
    /// Set while something is happening to the building.
    pub disaster: Option<Disaster>,
    pub paused: bool,
    /// Simulated seconds per real second, smoothed.
    pub pace: f32,
    /// The last thing that could not be done, in words.
    pub message: String,
    /// Every word on the screen and its middle, kept up to date when there is a list here. For
    /// tests that press buttons by name.
    pub seen: Option<Vec<(String, egui::Pos2)>>,
    ctx: egui::Context,
    painter: Painter,
    screen: Option<Screen>,
    /// Slider positions while they are being dragged.
    held: HashMap<String, f64>,
    size: (u32, u32),
    fresh: bool,
    still: u32,
}

impl std::fmt::Debug for Studio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Studio").field("chosen", &self.chosen).field("cut", &self.cut).field("look", &self.look).finish_non_exhaustive()
    }
}

const PINK: Color32 = Color32::from_rgb(255, 62, 165);
const INK: Color32 = Color32::from_rgb(17, 15, 22);
const PLUM: Color32 = Color32::from_rgb(38, 32, 48);
const PALE: Color32 = Color32::from_rgb(236, 230, 242);
const DIM: Color32 = Color32::from_rgb(158, 148, 170);

fn dress(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    ctx.global_style_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 8.0);
        s.spacing.button_padding = egui::vec2(11.0, 6.0);
        s.spacing.slider_width = 168.0;
        s.spacing.combo_width = 168.0;
        let v = &mut s.visuals;
        v.panel_fill = INK;
        v.window_fill = INK;
        v.override_text_color = Some(PALE);
        v.selection.bg_fill = PINK.gamma_multiply(0.55);
        v.selection.stroke.color = PALE;
        v.slider_trailing_fill = true;
        let round = egui::CornerRadius::same(8);
        for w in [&mut v.widgets.noninteractive, &mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open] {
            w.corner_radius = round;
        }
        v.widgets.inactive.weak_bg_fill = PLUM;
        v.widgets.inactive.bg_fill = PLUM;
        v.widgets.hovered.weak_bg_fill = Color32::from_rgb(64, 48, 78);
        v.widgets.active.weak_bg_fill = PINK.gamma_multiply(0.6);
    });
}

/// Collects the words in a shape.
fn read(s: &egui::Shape, out: &mut Vec<(String, egui::Pos2)>) {
    match s {
        egui::Shape::Vec(v) => v.iter().for_each(|s| read(s, out)),
        egui::Shape::Text(t) => out.push((t.galley.text().to_string(), t.pos + t.galley.rect.center().to_vec2())),
        _ => {}
    }
}

fn small(text: &str) -> RichText {
    RichText::new(text).size(11.5).color(DIM)
}

impl Studio {
    /// # Errors
    /// When the graphics card cannot draw the building.
    pub fn new(dev: &wgpu::Device, brief: Brief) -> Result<Self, ScatterError> {
        let project = Project::new(brief);
        let (frame, shapes) = dressed(&project.building);
        let ctx = egui::Context::default();
        dress(&ctx);
        let mut s = Self {
            look: Look { at: Vec3::ZERO, yaw: 0.62, pitch: -0.24, away: 20.0, walking: false },
            project,
            cut: Cut::Nothing,
            day: Daylight::default(),
            chosen: None,
            ladder: Vec::new(),
            frame,
            shapes: Some(shapes),
            disaster: None,
            paused: false,
            pace: 0.0,
            message: String::new(),
            seen: None,
            ctx,
            painter: Painter::new(dev)?,
            screen: None,
            held: HashMap::new(),
            size: (0, 0),
            fresh: true,
            still: 0,
        };
        s.step_back();
        Ok(s)
    }

    /// The egui context, for a window that turns its events into egui's.
    #[must_use]
    pub fn egui(&self) -> &egui::Context {
        &self.ctx
    }

    /// The parts as they are now, whole or in pieces.
    #[must_use]
    pub fn parts(&self) -> &[Part] {
        self.disaster.as_ref().map_or(&self.frame.parts, |d| &d.wreck.parts)
    }

    fn step_back(&mut self) {
        let (lo, hi, _) = self.project.building.extent();
        // roofs and chimneys too
        let top = self.frame.parts.iter().map(|p| p.center.z + p.reach().z).fold(3.0, f32::max);
        let (dx, dy) = ((hi[0] - lo[0]) as f32, (hi[1] - lo[1]) as f32);
        self.look.at = Vec3::new((lo[0] + hi[0]) as f32 * 0.5, (lo[1] + hi[1]) as f32 * 0.5, top * 0.45);
        self.look.away = Vec3::new(dx, dy, top).length() * 1.45;
        self.look.walking = false;
        if self.look.pitch > -0.1 {
            self.look.pitch = -0.24;
        }
    }

    /// The floor and the middle and size of what is selected.
    fn place(&self) -> Option<(usize, Vec3, f32)> {
        let b = &self.project.building;
        let s = match self.chosen? {
            Target::Building => return None,
            Target::Storey(s) => s,
            Target::Room(id) => b.room(id)?.0,
            Target::Wall(id) => b.wall(id)?.0,
            Target::Item(id) => b.item(id)?.0,
        };
        let st = b.storeys.get(s)?;
        // an item is shown in its room
        let room = match self.chosen? {
            Target::Item(id) => Some(b.item(id)?.1),
            Target::Room(id) => Some(b.room(id)?.1),
            _ => None,
        };
        let (lo, hi) = room.map_or_else(|| { let (a, z, _) = b.extent(); (a, z) }, |r| r.bounds());
        let mid = Vec3::new((lo[0] + hi[0]) as f32 * 0.5, (lo[1] + hi[1]) as f32 * 0.5, st.elevation as f32 + 0.6);
        Some((s, mid, Vec2::new((hi[0] - lo[0]) as f32, (hi[1] - lo[1]) as f32).length()))
    }

    /// Builds the parts again after the plan changed.
    fn rebuild(&mut self) {
        let b = &self.project.building;
        let shapes;
        (self.frame, shapes) = dressed(b);
        self.shapes = Some(shapes);
        self.disaster = None;
        self.fresh = true;
        if let Cut::Above(s) = self.cut
            && s >= b.storeys.len()
        {
            self.cut = Cut::Nothing;
        }
        let gone = |t: &Target| match *t {
            Target::Building => false,
            Target::Storey(s) => s >= b.storeys.len(),
            Target::Room(id) => b.room(id).is_none(),
            Target::Wall(id) => b.wall(id).is_none(),
            Target::Item(id) => b.item(id).is_none(),
        };
        self.ladder.retain(|t| !gone(t));
        if self.chosen.as_ref().is_some_and(gone) {
            self.chosen = self.ladder.first().copied();
        }
    }

    /// Selects what the ray hits; the same spot again takes the next larger thing.
    fn click(&self, p: Vec2, aspect: f32) -> Option<Wish> {
        let b = &self.project.building;
        let parts = self.parts();
        let way = self.look.ray(p, aspect);
        let gone = |i: usize| self.cut.hides(b, &parts[i]) || self.disaster.as_ref().is_some_and(|d| d.wreck.gone[i]);
        let hit = pick(parts, self.look.eye().at, way, gone)?;
        let ladder = Target::ladder(b, parts, &hit, way);
        let next = self.chosen.filter(|_| ladder == self.ladder).and_then(|c| ladder.iter().position(|&t| t == c)).map_or(0, |i| (i + 1) % ladder.len());
        Some(Wish::Select(ladder[next], ladder))
    }

    fn change(&mut self, edit: &Edit) {
        match self.project.apply(edit) {
            Ok(()) => {
                self.message.clear();
                self.rebuild();
            }
            Err(why) => self.message = why,
        }
    }

    fn carry_out(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, wish: Wish) {
        self.still = 0;
        match wish {
            Wish::Select(t, ladder) => {
                self.repaint(queue, Some(t), self.cut);
                self.ladder = ladder;
                self.message.clear();
            }
            Wish::Turn(name, value) => {
                let t = self.chosen.unwrap_or_default();
                if let Some(e) = self.project.turn(t, &name, value) {
                    self.change(&e);
                }
            }
            Wish::Undo | Wish::Redo => {
                let done = if matches!(wish, Wish::Undo) { self.project.undo() } else { self.project.redo() };
                if done {
                    self.message.clear();
                    self.rebuild();
                }
            }
            Wish::Cut(c) => {
                if let Cut::Above(s) = c
                    && let Some(st) = self.project.building.storeys.get(s)
                {
                    // look down into the floor, which may be far below the middle of the building
                    let (lo, hi, _) = self.project.building.extent();
                    let wide = Vec2::new((hi[0] - lo[0]) as f32, (hi[1] - lo[1]) as f32).length();
                    let at = Vec3::new((lo[0] + hi[0]) as f32 * 0.5, (lo[1] + hi[1]) as f32 * 0.5, st.elevation as f32 + 0.8);
                    self.look = Look { at, yaw: self.look.yaw, pitch: self.look.pitch.min(-0.75), away: wide * 1.3 + 3.0, walking: false };
                }
                self.repaint(queue, self.chosen, c);
            }
            Wish::LookInside => {
                if let Some((s, mid, wide)) = self.place() {
                    self.repaint(queue, self.chosen, Cut::Above(s));
                    self.look = Look { at: mid, yaw: self.look.yaw, pitch: -0.95, away: wide * 1.5 + 2.5, walking: false };
                }
            }
            Wish::WalkIn => {
                if let Some((s, mid, wide)) = self.place() {
                    self.repaint(queue, self.chosen, Cut::Nothing);
                    let z = self.project.building.storeys[s].elevation as f32 + 1.65;
                    let way = Vec2::new(self.look.yaw.sin(), self.look.yaw.cos());
                    let back = (wide * 0.32).min(2.2);
                    self.look = Look { at: Vec3::new(mid.x - way.x * back, mid.y - way.y * back, z), pitch: -0.18, walking: true, ..self.look };
                }
            }
            Wish::StepBack => {
                self.repaint(queue, self.chosen, Cut::Nothing);
                self.step_back();
            }
            Wish::PutBack => {
                self.disaster = None;
                self.painter.set_creature(dev, queue, &[]);
                self.fresh = true;
            }
            Wish::Strike(cause) => {
                self.painter.set_creature(dev, queue, &[]);
                self.chosen = None;
                self.ladder.clear();
                self.paused = false;
                self.pace = 0.0;
                self.fresh = true;
                match Disaster::new(dev, queue, &self.project.building, self.frame.clone(), cause, &self.day) {
                    Ok(d) => self.disaster = Some(d),
                    Err(e) => self.message = format!("This graphics card cannot show that: {e}."),
                }
            }
        }
    }

    /// A new selection or cut only changes the looks of some parts.
    fn repaint(&mut self, queue: &wgpu::Queue, chosen: Option<Target>, cut: Cut) {
        let old = (std::mem::replace(&mut self.chosen, chosen), std::mem::replace(&mut self.cut, cut));
        if self.fresh {
            return;
        }
        let b = &self.project.building;
        let parts = self.disaster.as_ref().map_or(&self.frame.parts, |d| &d.wreck.parts);
        let look = |i: usize, (chosen, cut): (Option<Target>, Cut)| {
            // the whole building lit up would only be a pink building
            let lit = chosen.is_some_and(|t| t != Target::Building && t.holds(b, &parts[i]));
            (lit, cut.hides(b, &parts[i]))
        };
        let changed: Vec<u32> = (0..parts.len()).filter(|&i| look(i, old) != look(i, (chosen, cut))).map(|i| i as u32).collect();
        let state = |i: usize| {
            let s = self.disaster.as_ref().map_or(State::default(), |d| d.state(i));
            let (selected, hidden) = look(i, (chosen, cut));
            State { selected, hidden: hidden || s.hidden, ..s }
        };
        if let Err(e) = self.painter.update(queue, parts, changed, state) {
            self.message = format!("The picture could not follow: {e}.");
        }
        if cut != old.1 {
            self.painter.refresh_sky();
        }
    }

    /// Lays out the interface, does what it asks for, moves the disaster on by `dt` seconds and
    /// paints everything into `out`, `size` pixels large. Returns egui's output, for the pointer,
    /// the clipboard and how soon to call again.
    #[allow(clippy::too_many_arguments)]
    pub fn frame(
        &mut self,
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        input: egui::RawInput,
        size: (u32, u32),
        dt: f32,
        out: &wgpu::TextureView,
        format: wgpu::TextureFormat,
    ) -> egui::FullOutput {
        if self.screen.as_ref().is_none_or(|s| s.format != format) {
            // egui wants a texture to point at before the first picture is there
            let blank = dev.create_texture(&wgpu::TextureDescriptor {
                label: Some("studio blank"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let mut paint = egui_wgpu::Renderer::new(dev, format, egui_wgpu::RendererOptions::default());
            let picture = paint.register_native_texture(dev, &blank.create_view(&Default::default()), wgpu::FilterMode::Linear);
            self.screen = Some(Screen { paint, format, picture });
        }
        let mut wishes = Vec::new();
        let before = self.look;
        let ctx = self.ctx.clone();
        let mut full = ctx.run_ui(input, |ui| self.lay_out(ui, &mut wishes));
        for w in wishes {
            self.carry_out(dev, queue, w);
        }
        self.still = if self.look == before { self.still.saturating_add(1) } else { 0 };
        self.picture(dev, queue, dt);
        if let Some(d) = &self.disaster
            && !self.paused
            && d.time < 60.0
        {
            ctx.request_repaint();
            self.still = 0;
        }
        if self.still < 14 {
            ctx.request_repaint();
        }
        // what was asked for after the layout still has to reach the window
        if self.still < 14 && let Some(v) = full.viewport_output.get_mut(&egui::ViewportId::ROOT) {
            v.repaint_delay = std::time::Duration::ZERO;
        }

        if let Some(seen) = &mut self.seen {
            seen.clear();
            full.shapes.iter().for_each(|c| read(&c.shape, seen));
        }
        let Some(s) = &mut self.screen else { return full };
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: full.pixels_per_point };
        for (id, set) in &full.textures_delta.set {
            for one in set {
                s.paint.update_texture(dev, queue, *id, one);
            }
        }
        let jobs = ctx.tessellate(std::mem::take(&mut full.shapes), full.pixels_per_point);
        let mut enc = dev.create_command_encoder(&Default::default());
        let more = s.paint.update_buffers(dev, queue, &mut enc, &jobs, &screen);
        {
            let mut pass = enc
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("studio"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: out, depth_slice: None, resolve_target: None, ops: Default::default() })],
                    ..Default::default()
                })
                .forget_lifetime();
            s.paint.render(&mut pass, &jobs, &screen);
        }
        queue.submit(more.into_iter().chain([enc.finish()]));
        for id in &full.textures_delta.free {
            s.paint.free_texture(id);
        }
        full
    }

    /// Draws the building if anything about the picture changed.
    fn picture(&mut self, dev: &wgpu::Device, queue: &wgpu::Queue, dt: f32) {
        // moving pictures are drawn plain; a still one gets four points a pixel
        let samples = if self.still >= 12 { 2 } else { 1 };
        if self.still > 12 && !self.fresh {
            return;
        }
        let b = &self.project.building;
        let (chosen, cut) = (self.chosen, self.cut);
        let dress = |p: &Part, s: State| State {
            selected: chosen.is_some_and(|t| t != Target::Building && t.holds(b, p)),
            hidden: s.hidden || cut.hides(b, p),
            ..s
        };
        let mut wrong = None;
        if std::mem::take(&mut self.fresh) {
            let parts = &self.frame.parts;
            if let Some(own) = self.shapes.take() {
                wrong = self.painter.set_shapes(dev, &own).err();
            }
            wrong = self.painter.set(dev, queue, b, parts, |i| dress(&parts[i], State::default())).err().or(wrong);
        }
        if let Some(d) = &mut self.disaster {
            if !self.paused {
                // slower than life rather than jumpy when the machine cannot keep up
                let steps = ((dt / STEP).round() as u32).clamp(1, 2);
                for _ in 0..steps {
                    d.step(dev, queue);
                }
                self.pace += (steps as f32 * STEP / dt.max(STEP) - self.pace) * 0.1;
            }
            // a cut belongs to where a part stood, not to where it fell
            let home = &self.frame.parts;
            wrong = d.show(&mut self.painter, dev, queue, b, |i, s| dress(&home[i], s)).err().or(wrong);
        }
        if let Some(e) = wrong {
            self.message = format!("The picture could not follow: {e}.");
            return;
        }
        let size = (self.size.0.max(1), self.size.1.max(1));
        let mut d = self.disaster.as_mut();
        let t = self.painter.draw(dev, queue, size, samples, &self.look.eye(), &self.day, &mut |enc, lit| {
            if let Some(d) = &mut d {
                d.draw(dev, queue, enc, lit);
            }
        });
        if let Some(s) = &mut self.screen {
            s.paint.update_egui_texture_from_wgpu_texture(dev, &t.create_view(&Default::default()), wgpu::FilterMode::Linear, s.picture);
        }
    }

    fn lay_out(&mut self, ui: &mut egui::Ui, wishes: &mut Vec<Wish>) {
        egui::Panel::bottom("disasters").exact_size(58.0).show(ui, |ui| self.bar(ui, wishes));
        egui::Panel::right("selection").exact_size(312.0).resizable(false).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| self.panel(ui, wishes));
        });
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(INK)).show(ui, |ui| self.scene(ui, wishes));
        ui.input_mut(|i| {
            use egui::{Key, KeyboardShortcut, Modifiers};
            if i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::Z)) {
                wishes.push(Wish::Redo);
            }
            if i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::Z)) {
                wishes.push(Wish::Undo);
            }
            if i.key_pressed(Key::Escape) {
                wishes.push(Wish::StepBack);
            }
        });
    }

    fn scene(&mut self, ui: &mut egui::Ui, wishes: &mut Vec<Wish>) {
        let rect = ui.available_rect_before_wrap();
        let r = ui.allocate_rect(rect, Sense::click_and_drag());
        let ppp = ui.ctx().pixels_per_point();
        let size = ((rect.width() * ppp).round() as u32, (rect.height() * ppp).round() as u32);
        if size != self.size {
            self.size = size;
            self.still = 0;
        }
        if let Some(s) = &self.screen {
            let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            ui.painter().image(s.picture, rect, uv, Color32::WHITE);
        }
        let l = &mut self.look;
        let (drag, scroll, slide) = (r.drag_delta(), ui.input(|i| i.smooth_scroll_delta().y), ui.input(|i| i.modifiers.shift));
        let side = Vec3::new(l.yaw.cos(), -l.yaw.sin(), 0.0);
        let ahead = Vec3::new(l.yaw.sin(), l.yaw.cos(), 0.0);
        if drag != egui::Vec2::ZERO {
            if slide || r.dragged_by(egui::PointerButton::Middle) {
                let k = if l.walking { 0.01 } else { l.away * 0.0014 };
                l.at += (Vec3::Z * drag.y - side * drag.x) * k;
            } else {
                // drag the building around, but drag your own head the other way
                let k = if l.walking { -0.004 } else { 0.006 };
                l.yaw += drag.x * k;
                l.pitch -= drag.y * k;
            }
        }
        l.pitch = l.pitch.clamp(-1.5, if l.walking { 1.2 } else { 0.12 });
        if r.hovered() && scroll != 0.0 {
            l.away = (l.away * (-scroll * 0.0022).exp()).clamp(1.5, 300.0);
        }
        if !ui.ctx().egui_wants_keyboard_input() {
            let (go, right, dt) = ui.input(|i| {
                use egui::Key;
                let on = |a, b| f32::from(u8::from(i.key_down(a) || i.key_down(b)));
                (on(Key::W, Key::ArrowUp) - on(Key::S, Key::ArrowDown), on(Key::D, Key::ArrowRight) - on(Key::A, Key::ArrowLeft), i.stable_dt.min(0.1))
            });
            let fast = if slide { 2.5 } else { 1.0 };
            l.at += (ahead * go + side * right) * dt * fast * if l.walking { 1.8 } else { l.away * 0.5 };
        }
        if r.clicked()
            && let Some(p) = r.interact_pointer_pos()
        {
            let q = (p - rect.center()) / (rect.size() * 0.5);
            wishes.push(self.click(Vec2::new(q.x, -q.y), rect.aspect_ratio()).unwrap_or_else(|| Wish::Select(Target::Building, vec![Target::Building])));
        }
        if let Some(d) = &self.disaster {
            let say = format!("{:.1} s   ·   {:.0}% of real speed", d.time, self.pace * 100.0);
            ui.painter().text(rect.left_top() + egui::vec2(18.0, 16.0), egui::Align2::LEFT_TOP, say, egui::FontId::proportional(13.0), PALE);
        }
    }

    fn bar(&mut self, ui: &mut egui::Ui, wishes: &mut Vec<Wish>) {
        ui.horizontal_centered(|ui| {
            ui.label(small("BREAK IT"));
            let hit = |ui: &mut egui::Ui, name: &str| ui.button(RichText::new(name).size(14.0)).clicked();
            if hit(ui, "Big Crush") {
                wishes.push(Wish::Strike(Cause::Giant));
            }
            let burn = self.kindling();
            if ui.add_enabled(burn.is_some(), egui::Button::new(RichText::new("Set on fire").size(14.0))).on_hover_text("Starts at what you selected").clicked()
                && let Some(at) = burn
            {
                wishes.push(Wish::Strike(Cause::Fire(at)));
            }
            if hit(ui, "Earthquake") {
                wishes.push(Wish::Strike(Cause::Quake));
            }
            if self.disaster.is_some() {
                ui.separator();
                if hit(ui, if self.paused { "Go on" } else { "Pause" }) {
                    self.paused = !self.paused;
                    self.still = 0;
                }
                if ui.add(egui::Button::new(RichText::new("Put it back").size(14.0).color(Color32::WHITE)).fill(PINK.gamma_multiply(0.7))).clicked() {
                    wishes.push(Wish::PutBack);
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.button("Whole view").clicked() {
                    wishes.push(Wish::StepBack);
                }
                let mut cut = self.cut;
                for s in (0..self.project.building.storeys.len().min(8)).rev() {
                    let name = if s == 0 { "G".to_string() } else { s.to_string() };
                    ui.selectable_value(&mut cut, Cut::Above(s), name).on_hover_text("Lift off everything above this floor");
                }
                ui.selectable_value(&mut cut, Cut::Front, "Front off");
                ui.selectable_value(&mut cut, Cut::Nothing, "Whole");
                ui.label(small("SEE IN"));
                if cut != self.cut {
                    wishes.push(Wish::Cut(cut));
                }
            });
        });
    }

    /// Where a fire would start: at the selection, or at something soft on the ground floor.
    fn kindling(&self) -> Option<Vec3> {
        let b = &self.project.building;
        let parts = &self.frame.parts;
        self.chosen
            .filter(|t| *t != Target::Building)
            .and_then(|t| {
                let of = |thing: bool| parts.iter().find(|p| t.holds(b, p) && (!thing || p.kind == PartKind::Item)).map(|p| p.center);
                of(true).or_else(|| of(false))
            })
            .or_else(|| tinder(b, parts))
    }

    fn panel(&mut self, ui: &mut egui::Ui, wishes: &mut Vec<Wish>) {
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if ui.button("Undo").clicked() {
                wishes.push(Wish::Undo);
            }
            if ui.button("Redo").clicked() {
                wishes.push(Wish::Redo);
            }
        });
        ui.add_space(6.0);
        let t = self.chosen.unwrap_or_default();
        // the larger things it is part of, to step up without aiming
        if self.ladder.len() > 1 {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                for &step in self.ladder.iter().rev() {
                    let name = match step {
                        Target::Building => "Building",
                        Target::Storey(_) => "Floor",
                        Target::Room(_) => "Room",
                        Target::Wall(_) => "Wall",
                        Target::Item(_) => "Thing",
                    };
                    if ui.selectable_label(step == t, name).clicked() {
                        wishes.push(Wish::Select(step, self.ladder.clone()));
                    }
                }
            });
        }
        let title = self.project.title(t);
        let mut c = title.chars();
        let title = c.next().map_or(String::new(), |f| f.to_uppercase().chain(c).collect());
        ui.label(RichText::new(title).size(21.0).strong());
        if self.chosen.is_none() {
            ui.label(small("Click anything: a chair, a wall, a room. Click it again for the larger thing it belongs to."));
        }
        if self.disaster.is_some() {
            ui.label(small("Put the building back to change it."));
            return;
        }
        if t != Target::Building {
            ui.horizontal(|ui| {
                if ui.button("Look inside").clicked() {
                    wishes.push(Wish::LookInside);
                }
                if ui.button("Stand in it").clicked() {
                    wishes.push(Wish::WalkIn);
                }
            });
        }
        ui.add_space(8.0);
        let controls = self.project.controls(t);
        for c in &controls {
            self.control(ui, c, wishes);
        }
        if !self.message.is_empty() {
            ui.add_space(6.0);
            ui.label(RichText::new(&self.message).color(PINK));
        }
        let mass = self.frame.mass() / 1000.0;
        ui.add_space(14.0);
        ui.label(small(&format!("{} pieces, {:.0} t, all of them real: studs, wires, pipes, boards.", self.frame.parts.len(), mass)));
    }

    fn control(&mut self, ui: &mut egui::Ui, c: &Control, wishes: &mut Vec<Wish>) {
        match &c.kind {
            ControlKind::Slider { value, min, max, step, unit } => {
                ui.label(small(&c.name));
                let mut v = self.held.get(&c.name).copied().unwrap_or(*value);
                let places = if *step >= 1.0 { 0 } else { 2 };
                let mut slider = egui::Slider::new(&mut v, *min..=*max).step_by(*step).fixed_decimals(places);
                if !unit.is_empty() {
                    slider = slider.suffix(format!(" {unit}"));
                }
                if c.name == "Rooms per floor" {
                    slider = slider.custom_formatter(|n, _| if n < 0.5 { "auto".into() } else { format!("{n:.0}") });
                }
                let r = ui.add(slider);
                // egui moves a value between two steps to the nearest one by itself; nobody asked for that
                let near = min + ((value - min) / step).round() * step;
                // the building follows when the slider is let go
                if r.dragged() {
                    self.held.insert(c.name.clone(), v);
                } else if (self.held.remove(&c.name).is_some() || r.changed()) && (v - near).abs() > step * 0.25 {
                    wishes.push(Wish::Turn(c.name.clone(), v));
                }
            }
            ControlKind::Choice { options, chosen } => {
                ui.label(small(&c.name));
                let short = options.len() <= 3 && options.iter().map(String::len).sum::<usize>() < 36;
                let mut now = *chosen;
                if short {
                    ui.horizontal(|ui| {
                        for (i, o) in options.iter().enumerate() {
                            ui.selectable_value(&mut now, Some(i), o);
                        }
                    });
                } else {
                    let shown = chosen.map_or(if c.name == "Walls" { "as built" } else { "choose" }, |i| options[i].as_str());
                    egui::ComboBox::from_id_salt(&c.name).selected_text(shown).show_ui(ui, |ui| {
                        for (i, o) in options.iter().enumerate() {
                            ui.selectable_value(&mut now, Some(i), o);
                        }
                    });
                }
                if now != *chosen
                    && let Some(i) = now
                {
                    wishes.push(Wish::Turn(c.name.clone(), i as f64));
                }
            }
            ControlKind::Button => {
                if ui.add_sized([232.0, 30.0], egui::Button::new(&c.name)).clicked() {
                    wishes.push(Wish::Turn(c.name.clone(), 0.0));
                }
            }
        }
    }
}
