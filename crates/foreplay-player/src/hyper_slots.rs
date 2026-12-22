// SPDX-License-Identifier: MPL-2.0
//! Session selection with a separate quick slot. The displayed revision is
//! the expected revision at publish time, even during overwrite confirmation.
use super::*;
use foreplay_player::hyper::session::SaveInfo;

#[path = "hyper_preview.rs"]
mod preview;

const TITLES: [&str; 4] = ["Quick save", "Journey 1", "Journey 2", "Journey 3"];
type Row = Result<Option<SaveInfo>, String>;
pub(super) struct Slots {
    pub(super) local: Option<PathBuf>,
    pub(super) confirm: Option<usize>,
    entries: [Row; 4],
    photos: [Option<preview::Photo>; 4],
    pending: Option<preview::Request>,
    isolated: bool,
    wayfarer: bool,
}

impl Slots {
    pub(super) fn new(isolated: bool, wayfarer: bool) -> Self {
        Self {
            local: None,
            photos: std::array::from_fn(|_| None),
            pending: None,
            confirm: None,
            entries: std::array::from_fn(|_| Ok(None)),
            isolated,
            wayfarer,
        }
    }
    fn slot(&self, map: u32, i: usize) -> Result<SaveSlot, String> {
        self.named_slot(map, i, "")
    }
    fn named_slot(&self, map: u32, i: usize, suffix: &str) -> Result<SaveSlot, String> {
        let base = if self.wayfarer { "gds-wayfarer" } else { "gds" };
        let id = if i == 0 {
            format!("{base}-{map}")
        } else {
            format!("{base}-{map}-{i}")
        };
        let id = format!("{id}{suffix}");
        match &self.local {
            Some(folder) => SaveSlot::in_directory(folder, &id),
            None if self.isolated => return Err("Saves are disabled for window smoke tests".into()),
            None => SaveSlot::user("Foreplay", &id),
        }
        .map_err(|e| e.to_string())
    }
    pub(super) fn read(&mut self, game: &Campaign) {
        self.entries =
            std::array::from_fn(|i| self.slot(game.map, i).and_then(|slot| game.latest(&slot)));
        self.photos = std::array::from_fn(|i| self.read_photo(game.map, i));
        self.confirm = None;
    }
    fn newest(&self) -> Vec<usize> {
        let mut entries = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, r)| {
                r.as_ref()
                    .ok()?
                    .as_ref()
                    .filter(|s| s.compatible)
                    .map(|s| (i, s))
            })
            .collect::<Vec<_>>();
        entries.sort_by_key(|(i, s)| std::cmp::Reverse((s.unix_seconds, s.tick, s.revision, *i)));
        entries.into_iter().map(|(i, _)| i).collect()
    }
    fn put(&mut self, game: &mut Campaign, i: usize) -> Result<u64, String> {
        let slot = self.slot(game.map, i)?;
        let revision = self.entries[i]
            .as_ref()
            .map_err(Clone::clone)?
            .as_ref()
            .map(|s| s.revision);
        let result = game.save_to(&slot, revision);
        self.entries[i] = game.latest(&slot);
        if let Ok(revision) = result {
            self.request(game.map, i, revision);
        } else {
            self.photos[i] = self.read_photo(game.map, i);
        }
        self.confirm = None;
        result
    }
    pub(super) fn paint(&self, ui: &mut egui::Ui, selection: usize, save: bool) {
        let p = ui.painter();
        let dark = Color32::from_rgb(12, 23, 31);
        let fg = Color32::from_rgb(242, 241, 228);
        let muted = Color32::from_rgb(163, 185, 195);
        let gold = Color32::from_rgb(250, 202, 126);
        let label = |x, y, s: &str, size, c, display| {
            p.text(
                pos2(x, y),
                Align2::LEFT_CENTER,
                s,
                FontId::new(
                    size,
                    FontFamily::Name(if display { "Coast Display" } else { "Coast" }.into()),
                ),
                c,
            )
        };
        p.rect_filled(ui.max_rect(), 0., Color32::from_black_alpha(118));
        p.rect_filled(
            Rect::from_min_size(pos2(74., 53.), vec2(864., 614.)),
            10.,
            dark,
        );
        label(
            113.,
            114.,
            if save { "Save game" } else { "Load game" },
            36.,
            fg,
            true,
        );
        label(113., 167., "LOCAL SAVES", 14., muted, true);
        label(490., 167., "PROGRESS", 14., muted, true);
        label(735., 167., "PLAY TIME", 14., muted, true);
        for (i, row) in self.entries.iter().enumerate() {
            let active = i == selection;
            let replace = active && self.confirm == Some(i);
            let y = 195. + i as f32 * 96.;
            let rect = Rect::from_min_size(pos2(104., y), vec2(804., 88.));
            p.rect_filled(
                rect,
                5.,
                if active {
                    Color32::from_rgb(62, 53, 40)
                } else {
                    Color32::from_rgb(22, 36, 46)
                },
            );
            if active {
                p.rect_filled(Rect::from_min_size(rect.min, vec2(4., 88.)), 2., gold);
            }
            let accent = if active { gold } else { fg };
            let text_x = if let Some(photo) = &self.photos[i] {
                photo.paint(ui, y);
                258.
            } else {
                128.
            };
            label(text_x, y + 28., TITLES[i], 20., accent, true);
            match row {
                Ok(Some(s)) => {
                    let title = if s.version == 2 {
                        "Earlier recording".into()
                    } else {
                        s.scene
                            .chars()
                            .take(if self.photos[i].is_some() { 23 } else { 35 })
                            .collect::<String>()
                    };
                    label(text_x, y + 60., &title, 16., muted, false);
                    if replace {
                        label(490., y + 44., "Replace this save?", 20., gold, true);
                    } else {
                        if s.compatible {
                            let level = if s.version == 2 {
                                "Replay".to_owned()
                            } else {
                                format!("Level {}    {:.1} XP", s.level, s.xp.abs())
                            };
                            label(490., y + 29., &level, 17., accent, false);
                        } else {
                            label(490., y + 29., "Different project build", 16., muted, false);
                        }
                        label(
                            490.,
                            y + 60.,
                            &format!("Revision {}", s.revision),
                            15.,
                            muted,
                            false,
                        );
                        label(721., y + 43., &duration(s.tick), 18., accent, false);
                    }
                }
                Ok(None) => {
                    label(128., y + 60., "Empty", 16., muted, false);
                }
                Err(_) => {
                    label(128., y + 60., "Unavailable", 16., muted, false);
                }
            }
        }
        let hint = if self.confirm == Some(selection) {
            "Enter   Confirm replacement        Esc   Cancel"
        } else if save {
            "Enter   Save here        Esc   Back"
        } else {
            "Enter   Restore        Esc   Back"
        };
        label(114., 621., hint, 17., gold, false);
    }
}

fn duration(ticks: u32) -> String {
    let s = ticks / 120;
    format!("{:02} h   {:02} m   {:02} s", s / 3600, s / 60 % 60, s % 60)
}
impl View {
    pub(super) fn browse(&mut self, save: bool) {
        self.slots.read(&self.game);
        self.return_to = self.page;
        self.switch(if save { Page::Save } else { Page::Load });
        self.selection = if save {
            (1..4)
                .find(|i| matches!(self.slots.entries[*i], Ok(None)))
                .unwrap_or(1)
        } else {
            self.slots.newest().first().copied().unwrap_or(0)
        };
    }
    pub(super) fn choose_slot(&mut self) {
        let i = self.selection;
        if self.page == Page::Load {
            match &self.slots.entries[i] {
                Ok(Some(s)) if s.compatible => {
                    if let Err(e) = self.restore_slot(i) {
                        self.tell(e);
                    }
                }
                Ok(Some(_)) => self.tell("This slot belongs to a different build"),
                Ok(None) => self.tell("Empty slot"),
                Err(e) => self.tell(e.clone()),
            }
        } else if matches!(self.slots.entries[i], Ok(Some(_))) && self.slots.confirm != Some(i) {
            self.slots.confirm = Some(i);
        } else {
            match self.slots.put(&mut self.game, i) {
                Ok(_) => {
                    self.switch(Page::Pause);
                    self.tell(format!("Saved     /     {}", TITLES[i]));
                }
                Err(e) => self.tell(e),
            }
        }
    }
    pub(super) fn quick_save(&mut self) {
        match self.slots.put(&mut self.game, 0) {
            Ok(n) => self.tell(format!("Quick save     /     Revision {n}")),
            Err(e) => self.tell(e),
        }
    }
    pub(super) fn resume_latest(&mut self) {
        self.slots.read(&self.game);
        let mut fault = None;
        for i in self.slots.newest() {
            match self.restore_slot(i) {
                Ok(()) => return,
                Err(e) => fault = Some(e),
            }
        }
        self.tell(fault.unwrap_or_else(|| "No compatible saved game".into()));
    }
    pub(super) fn restore_slot(&mut self, i: usize) -> Result<(), String> {
        let slot = self.slots.slot(self.game.map, i)?;
        let (game, backup) = self.game.load(&slot)?;
        self.tour = None;
        self.renderer.link.leave();
        self.slots.pending = None;
        self.passage = Default::default();
        self.renderer.actor.clear_replica();
        self.renderer.follow = None;
        self.renderer.reset_residents();
        self.game = game;
        self.sync_body(true);
        self.slots.read(&self.game);
        self.switch(Page::Game);
        self.tell(if backup {
            "Previous save recovered"
        } else {
            "Game restored"
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn playback_duration_and_latest_compatible() {
        assert_eq!(duration(120 * 3661 + 119), "01 h   01 m   01 s");
        let mut slots = Slots::new(true, false);
        assert!(slots.slot(45, 0).is_err());
        let row = |t, compatible| {
            Ok(Some(SaveInfo {
                unix_seconds: t,
                tick: 4,
                preview_key: (1, 0),
                revision: 1,
                version: 3,
                map: 45,
                level: 1,
                xp: 0.,
                scene: String::new(),
                compatible,
            }))
        };
        slots.entries = [
            row(10, true),
            row(20, true),
            row(30, false),
            Err("corrupt".into()),
        ];
        assert_eq!(slots.newest(), vec![1, 0]);
    }
}
