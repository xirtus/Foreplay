// SPDX-License-Identifier: GPL-3.0-only
//! A hand that clicks on the real panel, without a window.

use egui::{Event, Modifiers, PointerButton, Pos2, Rect, vec2};
use foreplay_face_studio::FaceStudioPanel;

pub struct Hand {
    pub ctx: egui::Context,
    pub panel: FaceStudioPanel,
    time: f64,
    size: egui::Vec2,
    /// Textures since the last time a screen took them.
    pub brought: Vec<egui::TexturesDelta>,
}

impl Hand {
    pub fn new(size: [f32; 2]) -> Self {
        let mut panel = FaceStudioPanel::default();
        panel.seen = Some(Vec::new());
        let ctx = egui::Context::default();
        ctx.set_visuals(egui::Visuals::dark());
        // Things move at once, so that a click lands where they are.
        ctx.all_styles_mut(|s| s.animation_time = 0.0);
        let mut h = Self {
            ctx,
            panel,
            time: 0.0,
            size: size.into(),
            brought: Vec::new(),
        };
        h.frame(Vec::new());
        h.frame(Vec::new());
        h
    }

    pub fn frame(&mut self, events: Vec<Event>) -> egui::FullOutput {
        self.time += 1.0 / 60.0;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            max_texture_side: Some(4096),
            time: Some(self.time),
            events,
            focused: true,
            ..Default::default()
        };
        let panel = &mut self.panel;
        let mut full = self.ctx.run_ui(input, |ui| panel.ui(ui));
        self.brought.push(std::mem::take(&mut full.textures_delta));
        full
    }

    fn button(at: Pos2, pressed: bool) -> Event {
        Event::PointerButton {
            pos: at,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        }
    }

    pub fn drag(&mut self, from: Pos2, to: Pos2) {
        self.frame(vec![Event::PointerMoved(from)]);
        self.frame(vec![Self::button(from, true)]);
        if to != from {
            for k in 1..=3 {
                self.frame(vec![Event::PointerMoved(from.lerp(to, k as f32 / 3.0))]);
            }
        }
        self.frame(vec![Self::button(to, false)]);
        self.frame(Vec::new());
        // A second click soon after would count as a double click.
        self.time += 1.0;
    }

    pub fn find(&self, id: &str) -> Option<Rect> {
        self.panel
            .seen
            .as_ref()?
            .iter()
            .find(|w| w.0 == id)
            .map(|w| w.1)
    }

    /// Scrolls the page until the thing can be clicked, and says where it is.
    pub fn reach(&mut self, id: &str) -> Rect {
        let area = Rect::from_min_max(
            egui::pos2(0.0, 180.0),
            self.size.to_pos2() - vec2(0.0, 12.0),
        );
        for _ in 0..90 {
            let at = self
                .find(id)
                .unwrap_or_else(|| panic!("nothing on screen is {id:?}, only {:?}", self.names()));
            let away = if at.bottom() > area.bottom() {
                at.bottom() - area.bottom()
            } else {
                at.top().min(area.top()) - area.top()
            };
            if away == 0.0 || at.left() < self.size.x - 360.0 {
                return at;
            }
            let page = egui::pos2(self.size.x - 100.0, self.size.y * 0.6);
            let by = vec2(0.0, -away.clamp(-300.0, 300.0) - away.signum() * 4.0);
            self.frame(vec![
                Event::PointerMoved(page),
                Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: by,
                    phase: egui::TouchPhase::Move,
                    modifiers: Modifiers::NONE,
                },
            ]);
            for _ in 0..12 {
                self.frame(Vec::new());
            }
            if self.find(id) == Some(at) {
                return at;
            }
        }
        panic!("{id:?} cannot be reached");
    }

    pub fn names(&self) -> Vec<String> {
        self.panel
            .seen
            .iter()
            .flatten()
            .map(|w| w.0.clone())
            .collect()
    }

    pub fn press(&mut self, id: &str) {
        let at = self.reach(id).center();
        self.drag(at, at);
    }

    /// Takes hold of a dial's track at one share of its length and goes to another.
    pub fn turn(&mut self, id: &str, from: f32, to: f32) {
        let r = self.reach(id);
        let at = |t: f32| egui::pos2(r.left() + 7.0 + (r.width() - 14.0) * t, r.bottom() - 10.5);
        self.drag(at(from), at(to));
    }

    pub fn write(&mut self, id: &str, text: &str) {
        self.press(id);
        self.frame(vec![Event::Key {
            key: egui::Key::A,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::COMMAND,
        }]);
        self.frame(vec![Event::Text(text.into())]);
        self.frame(Vec::new());
    }
}

impl Drop for Hand {
    fn drop(&mut self) {
        for delta in &mut self.brought {
            delta.clear();
        }
    }
}
