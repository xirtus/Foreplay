// SPDX-License-Identifier: MPL-2.0
//! WBP_Settings top tabs. Only represent options with live runtime effects.
//! Bindings are read from the same Enhanced Input contexts as hyper_keys.
use super::*;

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
#[serde(default)]
pub(crate) struct Options {
    pub(crate) show_hud: bool,
    pub(crate) zoom: f32,
    pub(crate) brightness: f32,
    pub(crate) shadows: bool,
    pub(crate) post: bool,
    pub(crate) golden: bool,
    pub(crate) master: f32,
    pub(crate) music: f32,
    pub(crate) effects: f32,
    pub(crate) speech: f32,
    pub(crate) walk: bool,
    pub(crate) sensitivity_x: f32,
    pub(crate) sensitivity_y: f32,
    pub(crate) invert_y: bool,
    pub(crate) invert_x: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            show_hud: true,
            zoom: 3.75,
            brightness: 1.,
            shadows: true,
            post: true,
            golden: true,
            master: 1.,
            music: 1.,
            effects: 1.,
            speech: 1.,
            walk: false,
            sensitivity_x: 1.,
            sensitivity_y: 1.,
            invert_x: false,
            invert_y: false,
        }
    }
}
fn limit(v: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return default;
    }
    let x = if v.is_finite() { v } else { default };
    (x.clamp(lo, hi) * 1000.)
        .round()
        .mul_add(0.001, 0.)
        .clamp(lo, hi)
}
impl Options {
    pub(crate) fn validate(&mut self, min_zoom: f32, max_zoom: f32) {
        self.zoom = limit(self.zoom, min_zoom, max_zoom, 3.75);
        self.brightness = limit(self.brightness, 0.5, 1.5, 1.);
        for v in [
            &mut self.master,
            &mut self.music,
            &mut self.effects,
            &mut self.speech,
        ] {
            *v = limit(*v, 0., 1., 1.);
        }
        for v in [&mut self.sensitivity_x, &mut self.sensitivity_y] {
            *v = limit(*v, 0.25, 3., 1.);
        }
    }
    pub(crate) fn adjust(
        &mut self,
        tab: usize,
        selection: usize,
        direction: i32,
        min_zoom: f32,
        max_zoom: f32,
    ) {
        if direction == 0 {
            return;
        }
        let n = direction.signum() as f32;
        match (tab, selection) {
            (0, 0) => self.show_hud = !self.show_hud,
            (0, 1) => self.zoom += n * 0.25,
            (1, 0) => self.brightness += n * 0.05,
            (1, 1) => self.shadows = !self.shadows,
            (1, 2) => self.post = !self.post,
            (1, 3) => self.golden = !self.golden,
            (2, 0) => self.master += n * 0.05,
            (2, 1) => self.music += n * 0.05,
            (2, 2) => self.effects += n * 0.05,
            (2, 3) => self.speech += n * 0.05,
            (3, 0) => self.walk = !self.walk,
            (4, 0) => self.sensitivity_x += n * 0.1,
            (4, 1) => self.sensitivity_y += n * 0.1,
            (4, 2) => self.invert_y = !self.invert_y,
            (4, 3) => self.invert_x = !self.invert_x,
            _ => return,
        }
        self.validate(min_zoom, max_zoom);
    }
    fn describe(&self, tab: usize, i: usize) -> (String, Option<f32>) {
        let on = |v| ((if v { "On" } else { "Off" }).into(), None);
        let level = |v: f32| (format!("{:.0}%", v * 100.), Some(v));
        match (tab, i) {
            (0, 0) => on(self.show_hud),
            (0, 1) => (format!("{:.2} m", self.zoom), None),
            (1, 0) => (
                format!("{:.0}%", self.brightness * 100.),
                Some(self.brightness - 0.5),
            ),
            (1, 1) => on(self.shadows),
            (1, 2) => on(self.post),
            (1, 3) => (
                (if self.golden { "Golden" } else { "Project" }).into(),
                None,
            ),
            (2, 0) => level(self.master),
            (2, 1) => level(self.music),
            (2, 2) => level(self.effects),
            (2, 3) => level(self.speech),
            (3, 0) => on(self.walk),
            (4, 0) | (4, 1) => {
                let v = if i == 0 {
                    self.sensitivity_x
                } else {
                    self.sensitivity_y
                };
                (format!("{v:.2}x"), Some((v - 0.25) / 2.75))
            }
            (4, 2) => on(self.invert_y),
            (4, 3) => on(self.invert_x),
            _ => unreachable!("unknown setting"),
        }
    }
}

const ROWS: [&[&str]; 5] = [
    &["Show interface", "Camera distance"],
    &["Brightness", "Shadows", "Post processing", "World style"],
    &["Overall volume", "Music", "Sound effects", "Dialogue"],
    &["Start walking"],
    &[
        "X-axis sensitivity",
        "Y-axis sensitivity",
        "Invert vertical axis",
        "Invert horizontal axis",
    ],
];
const NOTES: [&[&str]; 5] = [
    &[
        "Show the resource gauges, interaction prompts and movement hints while exploring.",
        "Change the default distance between the player and third-person camera.",
    ],
    &[
        "Adjust scene luminance without changing the menu palette.",
        "Cast directional shadows across nearby surfaces.",
        "Apply the final image effects to the rendered world.",
        "F6 switches between the project palette and detailed Golden surfaces.",
    ],
    &[
        "Control the combined game mix.",
        "Adjust the soundtrack independently of nearby events.",
        "Adjust footsteps, weather, interactions and interface cues.",
        "Adjust nearby speech. Captions stay on.",
    ],
    &["Use walking speed when starting a session. Active keyboard bindings are shown below."],
    &[
        "Adjust horizontal look speed.",
        "Adjust vertical look speed.",
        "Reverse vertical camera motion.",
        "Reverse horizontal camera motion.",
    ],
];

pub(super) fn bindings(archive: &Path) -> Result<Vec<(String, String)>, String> {
    #[derive(Deserialize)]
    struct Input {
        contexts: Vec<Context>,
    }
    #[derive(Deserialize)]
    struct Context {
        name: String,
        mappings: Vec<Binding>,
    }
    #[derive(Deserialize)]
    struct Binding {
        key: String,
        action: String,
    }
    let input: Input =
        serde_json::from_slice(&read(&archive.join("gameplay/input.json"), 8 << 20)?)
            .map_err(|e| format!("input settings: {e}"))?;
    let mut rows = Vec::new();
    for context in input.contexts {
        if !matches!(
            context.name.as_str(),
            "IM_Movement" | "IM_Camera" | "IM_Interaction" | "IM_OpenInventory"
        ) {
            continue;
        }
        for binding in context.mappings {
            if binding.key.starts_with("Gamepad") {
                continue;
            }
            let label = match binding.action.as_str() {
                "IA_MoveForward" => "Forward",
                "IA_MoveBackward" => "Back",
                "IA_MoveLeft" => "Left",
                "IA_MoveRight" => "Right",
                "IA_Jump" => "Jump",
                "IA_Dodge" => "Dodge",
                "IA_Crouch" => "Crouch",
                "IA_Walk" => "Toggle walk",
                "IA_Sprint" => "Sprint",
                "IA_FirstPerson_ThirdPerson_Switch" => "Camera",
                "IA_ShoulderCamera_Switch" => "Shoulder",
                "IA_TryInteract" => "Interact",
                "IA_OpenClose_OpenInventory" => "Inventory",
                "IA_Toggle_Jetpack" => "Jetpack",
                "IA_ThirdPerson_Camera_ZoomIn" => "Zoom",
                _ => continue,
            };
            rows.push((label.into(), binding.key));
        }
    }
    if rows.is_empty() {
        return Err("missing keyboard contexts".into());
    }
    Ok(rows)
}

impl Widgets {
    pub(crate) fn keyboard(&mut self, rows: Vec<(String, String)>, capturing: bool) {
        self.keys = rows;
        self.capturing = capturing;
    }
    pub(crate) fn settings_count(&self, tab: usize) -> usize {
        if tab == 3 {
            return 1 + self.keys.len().min(15);
        }
        ROWS.get(tab).map_or(0, |r| r.len())
    }
    pub(crate) fn settings_tab_hit(&self, pos: Pos2) -> Option<usize> {
        self.tabs.iter().position(|r| r.contains(pos))
    }
    pub(crate) fn settings(
        &mut self,
        ui: &mut egui::Ui,
        tab: usize,
        selection: usize,
        options: &Options,
    ) -> bool {
        self.tabs.clear();
        self.hits.clear();
        let Some(rows) = ROWS.get(tab) else {
            return false;
        };
        let c = Canvas::new(ui, &self.art);
        let s = c.scale;
        let point = |x: f32, y: f32| c.rect.center() + vec2(x, y) * s;
        c.backing(self.spec.background, 172);
        let panel = c.bounds(point(0., 0.), 1530., 870.);
        c.fill(panel, Color::from_rgba_unmultiplied(15, 24, 33, 235));
        c.image(8404, panel, Color::from_white_alpha(69));
        c.line(
            c.bounds(point(-433., -354.), 550., 70.),
            &self.spec.buttons[1].label.to_uppercase(),
            49.,
            LIGHT,
            Align2::LEFT_CENTER,
        );
        for (i, name) in self.spec.settings.iter().enumerate() {
            let r = c.bounds(point(-568. + 284. * i as f32, -241.), 277., 78.);
            let active = tab == i;
            if active {
                c.fill(r, Color::from_rgba_unmultiplied(188, 148, 84, 58));
                c.fill(
                    Rect::from_min_size(
                        r.left_bottom() - vec2(0., 3.) * s,
                        vec2(r.width(), 3. * s),
                    ),
                    GOLD,
                );
            }
            c.text(
                r.center(),
                256.,
                &name.to_uppercase(),
                29.,
                if active { GOLD } else { LOW },
            );
            self.tabs.push(r);
        }
        for (i, name) in rows.iter().enumerate() {
            let active = i == selection;
            let rect = c.bounds(point(-246., -124. + i as f32 * 89.), 927., 81.);
            c.image(
                self.spec.inks[if active { "SelectedBase" } else { "NormalBase" }],
                rect,
                Color::WHITE,
            );
            if active {
                c.trim(rect);
            }
            let ink = if active { GOLD } else { LIGHT };
            c.line(
                c.bounds(rect.left_center() + vec2(255., 0.) * s, 450., 48.),
                name,
                30.,
                ink,
                Align2::LEFT_CENTER,
            );
            let (value, amount) = options.describe(tab, i);
            if let Some(t) = amount {
                let track = c.bounds(rect.right_center() - vec2(290., 0.) * s, 236., 8.);
                c.fill(track, Color::from_white_alpha(48));
                c.fill(
                    Rect::from_min_size(
                        track.min,
                        vec2(track.width() * t.clamp(0., 1.), track.height()),
                    ),
                    ink,
                );
            }
            c.text(
                rect.right_center() - vec2(88., 0.) * s,
                166.,
                &format!("<  {value}  >"),
                26.,
                ink,
            );
            self.hits.push(rect);
        }
        let i = selection.min(rows.len() - 1);
        let binding = (tab == 3 && selection > 0)
            .then(|| self.keys.get(selection - 1))
            .flatten();
        let hint = c.bounds(point(485., -116.), 427., 72.);
        c.line(
            hint,
            &binding.map_or(rows[i], |v| v.0.as_str()).to_uppercase(),
            27.,
            GOLD,
            Align2::LEFT_CENTER,
        );
        let info = c.painter.layout(
            match (binding, self.capturing) {
                (Some(_), true) => {
                    "Press a new key now. Esc cancels without changing this binding."
                }
                (Some(_), false) => {
                    "Press Enter to assign a key. Backspace clears all custom bindings."
                }
                _ => NOTES[tab][i],
            }
            .into(),
            FontId::proportional(26. * s),
            LOW,
            hint.width(),
        );
        c.painter.galley(hint.left_bottom(), info, LOW);
        if tab == 3 {
            for (index, (name, key)) in self.keys.iter().take(15).enumerate() {
                let x = -685. + (index / 5) as f32 * 307.;
                let y = -16. + (index % 5) as f32 * 63.;
                let row = c.bounds(point(x + 140., y), 298., 57.);
                let selected = selection == index + 1;
                if selected {
                    c.fill(row, Color::from_rgba_unmultiplied(188, 148, 84, 58));
                    c.trim(row);
                }
                self.hits.push(row);
                c.line(
                    c.bounds(point(x + 64., y), 128., 36.),
                    name,
                    23.,
                    LOW,
                    Align2::LEFT_CENTER,
                );
                let cap = c.bounds(point(x + 211., y), 138., 42.);
                c.fill(cap, Color::from_white_alpha(24));
                c.text(
                    cap.center(),
                    125.,
                    if selected && self.capturing {
                        "Press key"
                    } else {
                        key
                    },
                    22.,
                    if selected { GOLD } else { LIGHT },
                );
            }
        }
        c.text(
            point(0., 364.),
            1390.,
            if tab==3&&selection>0 {if self.capturing {"Press a key       Esc  Cancel"} else {"Up/Down  Select       Enter  Rebind       Backspace  Reset keys       Tab  Section       Esc  Return"}} else {"Up/Down  Select       Left/Right  Adjust       Tab  Switch section       Esc  Return"},
            25.,
            LIGHT,
        );
        true
    }
}

#[test]
fn all_live_controls_adjust_and_sanitize() {
    let mut o = Options::default();
    for (t, rows) in ROWS.iter().enumerate() {
        for i in 0..rows.len() {
            let before = o.describe(t, i);
            o.adjust(t, i, -1, 1., 6.);
            assert_ne!(before, o.describe(t, i));
            o.adjust(t, i, 1, 1., 6.);
            assert_eq!(before, o.describe(t, i));
        }
    }
    o.zoom = f32::NAN;
    o.music = -3.;
    o.effects = 20.;
    o.sensitivity_x = f32::INFINITY;
    o.validate(1., 2.);
    assert_eq!(
        (o.zoom, o.music, o.effects, o.sensitivity_x),
        (2., 0., 1., 1.)
    );
    assert_eq!(
        o,
        serde_json::from_slice(&serde_json::to_vec(&o).unwrap()).unwrap()
    );
}
