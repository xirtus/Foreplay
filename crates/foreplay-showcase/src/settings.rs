//! What the player can choose about the picture: which waterfall, how much spray, the forest
//! floor, light. [`GraphicsSettings`] is the one place these live; [`SettingsPanel`] changes them
//! while playing (P, or Esc in the window) and keeps them in a file for next time.
//!
//! Order, later wins: the defaults, `launch.graphics` of `Game.fpproject`, the saved file (live
//! play only), `FP_TRYST`, `--set falls=clumps,floor=full`.

use bevy_math::Vec2;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::play::app::Key;
use crate::play::{HudRect, HudText, PlayFrame};

/// The waterfall's water.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Falls {
    /// Gemini's: Neptune's glassy ribbons, droplet streaks and lit spray volume.
    #[default]
    Gemini,
    /// The same clear ribbons without the whitewater, and loose drops that are little lenses.
    Clear,
    /// Clear water simulated as it tears into threads and drops.
    Threads,
    /// Tryst's white water that keeps breaking into clumps, clear at the lip.
    Clumps,
    /// Tryst's sheets drawn out into long threads, like a slow photograph.
    Strands,
    /// Tryst's smooth, clear water, like a cup pouring (after Rainline's creek fall).
    Pour,
}

/// How much spray and mist hangs around the falls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Spray {
    Light,
    #[default]
    Normal,
    Heavy,
}

/// The ground under the trees.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Floor {
    /// Fernbank's own ferns.
    #[default]
    Simple,
    /// Tessera's ferns, fallen leaves, moss, sorrel, twigs and mushrooms.
    Full,
}

/// What people wear (`play::wardrobe`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Clothes {
    /// Bright neon colours.
    #[default]
    Colorful,
    /// Black, denim and deep colours.
    Dark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    pub falls: Falls,
    pub spray: Spray,
    pub floor: Floor,
    /// The eye opens up under trees.
    pub bright_woods: bool,
    /// Soft darkening in corners and where things touch.
    pub corner_shade: bool,
    /// The fine shadow map near the eye.
    pub fine_shadows: bool,
    /// Place, frame times and tyres on the screen.
    pub numbers: bool,
    pub clothes: Clothes,
}

impl Falls {
    /// Whether Neptune's falls draw any of it: sheets, or for the threads only the haze.
    #[must_use]
    pub fn neptune(self) -> bool {
        matches!(self, Falls::Gemini | Falls::Clear | Falls::Threads)
    }
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self { falls: Falls::default(), spray: Spray::default(), floor: Floor::default(), bright_woods: false, corner_shade: true, fine_shadows: true, numbers: false, clothes: Clothes::default() }
    }
}

/// A row of the panel: its key in files and flags, its label, and its choices (key, label).
struct Row {
    key: &'static str,
    label: &'static str,
    choices: &'static [(&'static str, &'static str)],
}

/// Beside the settings: what the keys do.
const KEYS: &[(&str, &str)] = &[
    ("W A S D", "walk"),
    ("Shift", "run"),
    ("Space", "jump, climb"),
    ("E", "talk, use, play"),
    ("F", "drive, ride, get out"),
    ("O", "doors and bonnets"),
    ("1 to 6, R", "weapons, reload"),
    ("Q", "strike"),
    ("X", "roll"),
    ("K", "skateboard"),
    ("B", "surfboard"),
    ("G, J", "wingsuit, jetpack"),
    ("Tab", "pack and craft"),
    ("V", "view"),
    ("T", "what enemies think"),
];

const ON_OFF: &[(&str, &str)] = &[("off", "Off"), ("on", "On")];
const ROWS: &[Row] = &[
    Row { key: "falls", label: "Waterfall", choices: &[("gemini", "Glassy (Gemini's)"), ("clear", "Clear"), ("threads", "Clear threads"), ("clumps", "Clumps"), ("strands", "Long strands"), ("pour", "Pouring")] },
    Row { key: "spray", label: "Spray and mist", choices: &[("light", "Light"), ("normal", "Normal"), ("heavy", "Heavy")] },
    Row { key: "floor", label: "Forest floor", choices: &[("simple", "Simple"), ("full", "Full")] },
    Row { key: "bright-woods", label: "Brighter woods", choices: ON_OFF },
    Row { key: "corner-shade", label: "Corner shading", choices: ON_OFF },
    Row { key: "fine-shadows", label: "Fine shadows", choices: ON_OFF },
    Row { key: "numbers", label: "Test numbers", choices: ON_OFF },
    Row { key: "clothes", label: "Clothes", choices: &[("colorful", "Colorful"), ("dark", "Dark")] },
];

impl GraphicsSettings {
    fn choice(&self, row: usize) -> usize {
        match row {
            0 => self.falls as usize,
            1 => self.spray as usize,
            2 => self.floor as usize,
            3 => usize::from(self.bright_woods),
            4 => usize::from(self.corner_shade),
            5 => usize::from(self.fine_shadows),
            6 => usize::from(self.numbers),
            _ => self.clothes as usize,
        }
    }

    fn choose(&mut self, row: usize, c: usize) {
        match row {
            0 => self.falls = [Falls::Gemini, Falls::Clear, Falls::Threads, Falls::Clumps, Falls::Strands, Falls::Pour][c],
            1 => self.spray = [Spray::Light, Spray::Normal, Spray::Heavy][c],
            2 => self.floor = [Floor::Simple, Floor::Full][c],
            3 => self.bright_woods = c == 1,
            4 => self.corner_shade = c == 1,
            5 => self.fine_shadows = c == 1,
            6 => self.numbers = c == 1,
            _ => self.clothes = [Clothes::Colorful, Clothes::Dark][c],
        }
    }

    /// Applies `falls=clumps,floor=full` and the like. Nothing changes if any part is unknown.
    pub fn set(&mut self, list: &str) -> Result<(), String> {
        let mut out = *self;
        for part in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (key, value) = part.split_once('=').ok_or_else(|| format!("graphics setting \"{part}\" should look like falls=clumps"))?;
            let row = ROWS.iter().position(|r| r.key == key).ok_or_else(|| format!("no graphics setting \"{key}\"; there are {:?}", ROWS.iter().map(|r| r.key).collect::<Vec<_>>()))?;
            let names: Vec<_> = ROWS[row].choices.iter().map(|c| c.0).collect();
            out.choose(row, names.iter().position(|n| *n == value).ok_or_else(|| format!("{key} is one of {names:?}, not \"{value}\""))?);
        }
        *self = out;
        Ok(())
    }

    /// `FP_TRYST`, the older switch: `iguazu` is the clumps, `tessera` the full forest floor.
    #[must_use]
    pub fn with_env(mut self) -> Self {
        if crate::tryst::wanted("iguazu") {
            self.falls = Falls::Clumps;
        }
        if crate::tryst::wanted("tessera") {
            self.floor = Floor::Full;
            self.bright_woods = true;
        }
        self
    }

    /// The settings kept in `path`, if there are any that can be read.
    #[must_use]
    pub fn load(path: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(path).ok()?;
        serde_json::from_str(&text).map_err(|e| eprintln!("[settings] {}: {e}; using the defaults", path.display())).ok()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

/// Where the settings are kept: `FP_SETTINGS`, else the user's own settings folder.
#[must_use]
pub fn settings_file() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(p) = var("FP_SETTINGS") {
        return Some(p);
    }
    let dir = if cfg!(target_os = "macos") {
        var("HOME").map(|h| h.join("Library/Application Support"))
    } else if cfg!(windows) {
        var("APPDATA")
    } else {
        var("XDG_CONFIG_HOME").or_else(|| var("HOME").map(|h| h.join(".config")))
    };
    Some(dir?.join("foreplay").join("graphics.json"))
}

/// The settings on screen, changed with the arrow keys.
#[derive(Clone, Debug, Default)]
pub struct SettingsPanel {
    pub settings: GraphicsSettings,
    pub open: bool,
    row: usize,
    file: Option<PathBuf>,
}

impl SettingsPanel {
    /// Changes are written to `file`, when there is one.
    #[must_use]
    pub fn new(settings: GraphicsSettings, file: Option<PathBuf>) -> Self {
        Self { settings, file, ..Default::default() }
    }

    /// Takes a key going down. `true`: it was for the panel, the game must not see it.
    pub fn key(&mut self, k: Key) -> bool {
        if k == Key::P {
            self.open = !self.open;
            return true;
        }
        if !self.open {
            return false;
        }
        let n = ROWS[self.row].choices.len();
        let step = match k {
            Key::Up => {
                self.row = (self.row + ROWS.len() - 1) % ROWS.len();
                return true;
            }
            Key::Down => {
                self.row = (self.row + 1) % ROWS.len();
                return true;
            }
            Key::Left => n - 1,
            Key::Right => 1,
            _ => return false,
        };
        self.settings.choose(self.row, (self.settings.choice(self.row) + step) % n);
        if let Some(f) = &self.file {
            if let Err(e) = self.settings.save(f) {
                eprintln!("[settings] not saved: {e}");
            }
        }
        true
    }

    /// Adds the panel to a frame, over the game's own HUD, and the test numbers if wanted.
    pub fn draw(&self, frame: &mut PlayFrame) {
        let (texts, rects) = std::mem::take(&mut frame.numbers);
        if self.settings.numbers {
            frame.hud.extend(texts);
            frame.rects.extend(rects);
        }
        if !self.open {
            return;
        }
        let (x, y, line) = (0.60, 0.26, 0.052);
        let (w, h) = (0.37, 0.15 + ROWS.len() as f32 * line);
        // the game's text would shine through the panel
        frame.marks.clear();
        frame.hud.retain(|t| t.pos.x < x - 0.25 || t.pos.y < y - 0.03 || t.pos.y > y + h);
        frame.rects.push(HudRect { pos: Vec2::new(x, y), size: Vec2::new(w, h), rgba: [0.03, 0.04, 0.05, 0.78] });
        let mut text = |tx: f32, ty: f32, size_px: f32, rgba: [f32; 4], s: String| frame.hud.push(HudText { pos: Vec2::new(tx, ty), size_px, rgba, text: s });
        text(x + 0.02, y + 0.022, 24.0, [1.0, 1.0, 1.0, 1.0], "Graphics".into());
        for (i, r) in ROWS.iter().enumerate() {
            let ty = y + 0.085 + i as f32 * line;
            let here = i == self.row;
            if here {
                frame.rects.push(HudRect { pos: Vec2::new(x + 0.01, ty - 0.012), size: Vec2::new(w - 0.02, line * 0.92), rgba: [0.95, 0.42, 0.32, 0.55] });
            }
            let c = if here { [1.0; 4] } else { [0.80, 0.84, 0.88, 1.0] };
            text(x + 0.02, ty, 18.0, c, r.label.into());
            let v = r.choices[self.settings.choice(i)].1;
            text(x + 0.20, ty, 18.0, c, if here { format!("< {v} >") } else { v.into() });
        }
        text(x + 0.02, y + h - 0.045, 13.0, [0.7, 0.75, 0.8, 1.0], "Up/Down pick   Left/Right change   P close".into());
        // and what every key does, on the other side
        let (x, w) = (0.03, 0.30);
        frame.rects.push(HudRect { pos: Vec2::new(x, y), size: Vec2::new(w, h), rgba: [0.03, 0.04, 0.05, 0.78] });
        let mut text = |tx: f32, ty: f32, size_px: f32, rgba: [f32; 4], s: &str| frame.hud.push(HudText { pos: Vec2::new(tx, ty), size_px, rgba, text: s.into() });
        text(x + 0.02, y + 0.022, 24.0, [1.0; 4], "Keys");
        for (i, (key, does)) in KEYS.iter().enumerate() {
            let ty = y + 0.08 + i as f32 * (h - 0.1) / KEYS.len() as f32;
            text(x + 0.02, ty, 15.0, [1.0, 0.85, 0.5, 1.0], key);
            text(x + 0.11, ty, 15.0, [0.88, 0.9, 0.92, 1.0], does);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_choice_can_be_set_by_name_and_reached_by_keys() {
        for (i, r) in ROWS.iter().enumerate() {
            for (c, (name, _)) in r.choices.iter().enumerate() {
                let mut s = GraphicsSettings::default();
                s.set(&format!("{}={name}", r.key)).unwrap();
                assert_eq!(s.choice(i), c, "{} {name}", r.key);
            }
        }
        let mut p = SettingsPanel::default();
        assert!(!p.key(Key::Right), "a closed panel leaves the keys to the game");
        assert!(p.key(Key::P) && p.open);
        for want in [Falls::Clear, Falls::Threads, Falls::Clumps, Falls::Strands, Falls::Pour, Falls::Gemini] {
            assert!(p.key(Key::Right));
            assert_eq!(p.settings.falls, want);
        }
        assert!(p.key(Key::Up) && p.key(Key::Left));
        assert_eq!(p.settings.clothes, Clothes::Dark);
        assert!(p.key(Key::Up) && p.key(Key::Left));
        assert!(p.settings.numbers);
        assert!(p.key(Key::Up) && p.key(Key::Left));
        assert!(!p.settings.fine_shadows);
        assert!(!p.key(Key::W), "walking still works");
    }

    #[test]
    fn a_wrong_setting_changes_nothing() {
        let mut s = GraphicsSettings::default();
        assert!(s.set("falls=clumps,floor=lava").is_err());
        assert!(s.set("fals=clumps").is_err());
        assert!(s.set("falls").is_err());
        assert_eq!(s, GraphicsSettings::default());
    }

    #[test]
    fn settings_survive_their_file() {
        let f = std::env::temp_dir().join(format!("fp-settings-{}", std::process::id())).join("graphics.json");
        let mut p = SettingsPanel::new(GraphicsSettings::default(), Some(f.clone()));
        p.key(Key::P);
        p.key(Key::Right);
        assert_eq!(GraphicsSettings::load(&f), Some(p.settings));
        // an older file without newer settings still loads
        std::fs::write(&f, r#"{"falls":"strands"}"#).unwrap();
        assert_eq!(GraphicsSettings::load(&f), Some(GraphicsSettings { falls: Falls::Strands, ..Default::default() }));
        std::fs::remove_dir_all(f.parent().unwrap()).unwrap();
    }
}
