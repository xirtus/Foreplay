// SPDX-License-Identifier: GPL-3.0-only
//! A game is a launch manifest, not an FSCN tab. Preserve all fields the
//! launcher doesn't edit and never run code from the folder being opened.
use super::*;
use serde_json::Value;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Debug)]
pub(super) struct Game {
    path: PathBuf,
    source: Vec<u8>,
    file: Value,
    dirty: bool,
}

impl Game {
    fn read(path: &Path) -> Result<Self, String> {
        let path = if path.is_dir() {
            path.join("Game.fpproject")
        } else {
            path.to_owned()
        };
        if !path.extension().is_some_and(|e| e == "fpproject") {
            return Err("Choose a Game.fpproject file or its folder.".into());
        }
        let path = path
            .canonicalize()
            .map_err(|e| format!("{} — {e}", path.display()))?;
        let source = fs::read(&path).map_err(|e| e.to_string())?;
        let file: Value = serde_json::from_slice(&source).map_err(|e| e.to_string())?;
        if file["engine"] != "foreplay" || !file["launch"].is_object() || !file["name"].is_string()
        {
            return Err("Expected a Foreplay game with a name and launch settings.".into());
        }
        Ok(Self {
            path,
            source,
            file,
            dirty: false,
        })
    }

    fn check_source(&self) -> Result<(), String> {
        if fs::read(&self.path).map_err(|e| e.to_string())? != self.source {
            return Err(
                "The project changed on disk. Reopen it to load the latest settings.".into(),
            );
        }
        Ok(())
    }

    fn save(&mut self) -> Result<(), String> {
        self.check_source()?;
        let mut bytes = serde_json::to_vec_pretty(&self.file).map_err(|e| e.to_string())?;
        bytes.push(b'\n');
        let tmp = self
            .path
            .with_extension(format!("fpproject.{}.tmp", std::process::id()));
        let mut f = fs::File::create_new(&tmp).map_err(|e| e.to_string())?;
        let result = (|| -> Result<(), String> {
            f.set_permissions(
                fs::metadata(&self.path)
                    .map_err(|e| e.to_string())?
                    .permissions(),
            )
            .map_err(|e| e.to_string())?;
            f.write_all(&bytes)
                .and_then(|_| f.sync_all())
                .map_err(|e| e.to_string())?;
            drop(f);
            self.check_source()?;
            fs::rename(&tmp, &self.path).map_err(|e| e.to_string())
        })();
        if let Err(e) = result {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        self.source = bytes;
        self.dirty = false;
        Ok(())
    }

    fn player_command(&self) -> Result<Command, String> {
        if self.dirty {
            return Err("Save your changes before running.".into());
        }
        self.check_source()?;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        if !root.join("crates/foreplay-player/Cargo.toml").is_file() {
            return Err(
                "This editor build needs its Foreplay engine checkout to launch the player.".into(),
            );
        }
        let mut cmd = Command::new("cargo");
        // Finder usually omits rustup from PATH. Supply its shims to the
        // child process while keeping the user's configured tools first.
        #[cfg(target_os = "macos")]
        if let Some(home) = std::env::home_dir() {
            let path = std::env::var_os("PATH").unwrap_or_default();
            let paths = std::env::split_paths(&path).chain([home.join(".cargo/bin")]);
            if let Ok(path) = std::env::join_paths(paths) {
                cmd.env("PATH", path);
            }
        }
        cmd.current_dir(root)
            .args([
                "run",
                "--locked",
                "--release",
                "-p",
                "foreplay-player",
                "--features",
                "gpl-showcase-genny",
                "--",
                "--project",
            ])
            .arg(&self.path);
        Ok(cmd)
    }

    fn controls(&mut self, ui: &mut Ui) {
        ui.heading(self.file["name"].as_str().unwrap_or_default());
        ui.weak(self.path.display().to_string());
        ui.add_space(8.);
        let plugins = self.file["plugins"].as_array().map_or(0, Vec::len);
        let launch = &mut self.file["launch"];
        ui.horizontal_wrapped(|ui| {
            ui.strong(launch["level"].as_str().unwrap_or("Engine default"));
            ui.separator();
            ui.label(format!("{plugins} plugins"));
            if let (Some(w), Some(h)) = (launch["width"].as_u64(), launch["height"].as_u64()) {
                ui.separator();
                ui.label(format!("{w} × {h}"));
            }
        });
        if let Some(spawn) = launch["spawn"].as_str() {
            let mut text = spawn.to_owned();
            ui.horizontal(|ui| {
                ui.label("Starting location");
                if ui.text_edit_singleline(&mut text).changed() {
                    launch["spawn"] = Value::String(text);
                    self.dirty = true;
                }
            });
        }
        ui.horizontal_wrapped(|ui| {
            for (key, label) in [
                ("bright_woods", "Woodland light"),
                ("fine_shadows", "Fine shadows"),
                ("corner_shade", "Contact shading"),
            ] {
                if let Some(mut enabled) = launch["graphics"][key].as_bool()
                    && ui.checkbox(&mut enabled, label).changed()
                {
                    launch["graphics"][key] = Value::Bool(enabled);
                    self.dirty = true;
                }
            }
        });
    }
}

impl ProjectManagerState {
    pub fn game_path(&self) -> Option<&Path> {
        self.game.as_ref().map(|game| game.path.as_path())
    }

    pub fn create_game(&mut self, path: &Path, name: &str) -> Result<(), String> {
        self.check_switch()?;
        if path.as_os_str().is_empty() || name.trim().is_empty() {
            return Err("Enter a game name and a new folder.".into());
        }
        foreplay_harness::template::new_sandbox(path, name.trim())?;
        self.open_game(path)
    }

    fn check_switch(&self) -> Result<(), String> {
        if self.game.as_ref().is_some_and(|game| game.dirty) {
            return Err("Save or discard your changes in Local game first.".into());
        }
        Ok(())
    }

    pub fn open_game(&mut self, path: &Path) -> Result<(), String> {
        self.check_switch()?;
        let game = Game::read(path)?;
        self.open_path = game.path.display().to_string();
        self.game = Some(game);
        self.active_tab = ProjectManagerTab::Projects;
        self.status_message = None;
        Ok(())
    }

    pub(crate) fn poll_player(&mut self, ctx: &egui::Context) {
        let Some(child) = self.player.as_mut() else {
            return;
        };
        match child.try_wait() {
            Ok(None) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(500));
                return;
            }
            Ok(Some(s)) if s.success() => self.status_message = Some("Player closed.".into()),
            Ok(Some(s)) => {
                self.status_message = Some(format!(
                    "Player exited with {s}. Check the launch terminal."
                ))
            }
            Err(e) => self.status_message = Some(e.to_string()),
        }
        self.player = None;
    }

    pub(super) fn show_game(&mut self, ui: &mut Ui) {
        ui.label("Game.fpproject or game folder");
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.open_path)
                    .desired_width((ui.available_width() - 78.).max(120.)),
            );
            if ui.button("Open").clicked() {
                let path = PathBuf::from(self.open_path.trim());
                if let Err(e) = self.open_game(&path) {
                    self.status_message = Some(e);
                }
            }
        });
        let Some(game) = self.game.as_mut() else {
            return;
        };
        ui.add_space(10.);
        ui.group(|ui| game.controls(ui));
        ui.add_space(10.);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(game.dirty, egui::Button::new("Save settings"))
                .clicked()
            {
                self.status_message =
                    Some(game.save().map_or_else(|e| e, |_| "Settings saved.".into()));
            }
            if ui
                .button(if game.dirty {
                    "Discard changes"
                } else {
                    "Reload"
                })
                .clicked()
            {
                match Game::read(&game.path) {
                    Ok(next) => {
                        *game = next;
                        self.status_message = None;
                    }
                    Err(e) => self.status_message = Some(e),
                }
            }
            let ready = self.player.is_none() && !game.dirty;
            let run = ui
                .add_enabled(
                    ready,
                    egui::Button::new(RichText::new("Run in player   F5").strong())
                        .fill(COLOR_ACCENT_BLUE),
                )
                .clicked();
            if ready && (run || ui.input(|i| i.key_pressed(egui::Key::F5))) {
                match game
                    .player_command()
                    .and_then(|mut cmd| cmd.spawn().map_err(|e| e.to_string()))
                {
                    Ok(child) => {
                        self.player = Some(child);
                        self.status_message = None;
                        ui.ctx().request_repaint();
                    }
                    Err(e) => self.status_message = Some(e),
                }
            }
        });
        if self.player.is_some() {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Building or running the native player…");
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_folder(test: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "foreplay-editor-{test}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    #[test]
    fn sandbox_creation_and_run_share_the_manifest() {
        let parent = temp_folder("create");
        let dest = parent.join("nested/Winter Walk");
        let mut state = ProjectManagerState::default();
        assert_eq!(state.selected_template, ProjectTemplate::Sandbox);
        state.create_game(&dest, "Winter Walk").unwrap();
        assert_eq!(state.active_tab, ProjectManagerTab::Projects);
        let file = dest.join("Game.fpproject").canonicalize().unwrap();
        assert_eq!(state.game_path(), Some(file.as_path()));
        assert!(dest.join("Cargo.toml").is_file());
        let game = state.game.as_ref().unwrap();
        assert_eq!(game.file["name"], "Winter Walk");
        assert_eq!(game.file["launch"]["level"], "trail-island");
        assert_eq!(game.file["launch"]["graphics"]["fine_shadows"], true);
        assert!(
            game.file["plugins"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p == "tessera-scatter")
        );
        let cmd = game.player_command().unwrap();
        assert_eq!(cmd.get_program(), "cargo");
        assert!(
            cmd.get_current_dir()
                .unwrap()
                .join("crates/foreplay-player/Cargo.toml")
                .is_file()
        );
        let args: Vec<_> = cmd.get_args().collect();
        assert_eq!(args[args.len() - 2], "--project");
        assert_eq!(args.last().copied(), Some(file.as_os_str()));
        assert!(state.create_game(&dest, "Duplicate").is_err());
        state.open_game(&file).unwrap();
        assert_eq!(state.game.as_ref().unwrap().file["name"], "Winter Walk");
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn preserve_custom_fields_and_protect_unsaved_and_external_edits() {
        let parent = temp_folder("save");
        fs::create_dir(&parent).unwrap();
        let file = parent.join("Game.fpproject");
        let mut state = ProjectManagerState::default();
        fs::write(&file, "{}").unwrap();
        assert!(state.open_game(&file).is_err());
        let mut expected = serde_json::json!({"engine":"foreplay","name":"Test","launch":{"spawn":"trail","custom":42},"plugins":["mine"]});
        fs::write(&file, expected.to_string()).unwrap();
        state.open_game(&file).unwrap();
        let game = state.game.as_mut().unwrap();
        game.file["launch"]["spawn"] = Value::String("town".into());
        game.dirty = true;
        assert!(game.player_command().is_err());
        assert!(state.open_game(&file).is_err());
        let game = state.game.as_mut().unwrap();
        game.save().unwrap();
        expected["launch"]["spawn"] = Value::String("town".into());
        assert_eq!(Game::read(&file).unwrap().file, expected);
        fs::write(&file, "external changes").unwrap();
        assert!(game.player_command().is_err());
        assert!(game.save().is_err());
        assert_eq!(fs::read_to_string(&file).unwrap(), "external changes");
        fs::remove_dir_all(parent).unwrap();
    }
}
