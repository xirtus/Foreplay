// SPDX-License-Identifier: GPL-3.0-only
//! Small pictures of people, hair, builds, teeth and expressions. Most come in
//! sheets with the tool (`cargo run --release -p foreplay-face-studio --example
//! cards` draws them); a missing one is drawn while the window is open.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

use egui::{Rect, TextureId, Vec2, pos2, vec2};
use foreplay_people::{Expression, FaceMuscles};
use foreplay_persona::face_studio::{FaceDraft, FaceStudio, Look, Picture};
use foreplay_persona::person_looks::{LOOK_PRESETS, LookArea, hair_name, hair_styles};

/// Cells along a row of a sheet.
pub const ROW: usize = 12;

/// The sheets that come with the tool: kind, picture, names.
const SHEETS: [(&str, &[u8], &str); 8] = [
    (
        "person",
        include_bytes!("../assets/person.jpg"),
        include_str!("../assets/person.txt"),
    ),
    (
        "hair",
        include_bytes!("../assets/hair.jpg"),
        include_str!("../assets/hair.txt"),
    ),
    (
        "teeth",
        include_bytes!("../assets/teeth.jpg"),
        include_str!("../assets/teeth.txt"),
    ),
    (
        "make-up",
        include_bytes!("../assets/make-up.jpg"),
        include_str!("../assets/make-up.txt"),
    ),
    (
        "feeling",
        include_bytes!("../assets/feeling.jpg"),
        include_str!("../assets/feeling.txt"),
    ),
    (
        "build",
        include_bytes!("../assets/build.jpg"),
        include_str!("../assets/build.txt"),
    ),
    (
        "outfit",
        include_bytes!("../assets/outfit.jpg"),
        include_str!("../assets/outfit.txt"),
    ),
    (
        "piece",
        include_bytes!("../assets/piece.jpg"),
        include_str!("../assets/piece.txt"),
    ),
];

/// Size of a cell of a sheet.
#[must_use]
pub fn cell(kind: &str) -> [usize; 2] {
    match kind {
        "build" | "outfit" => [120, 240],
        "piece" => [150, 200],
        "teeth" => [180, 110],
        _ => [160, 200],
    }
}

/// How the pictures of a kind are taken.
#[must_use]
pub fn shot(kind: &str) -> Look {
    let [width, height] = cell(kind);
    let base = Look {
        width,
        height,
        zoom: 0.92,
        ..Look::default()
    };
    match kind {
        "teeth" => Look {
            zoom: 4.2,
            aim: [0.0, -0.075],
            muscles: Expression::BigSmile.muscles(),
            ..base
        },
        // close enough to see the lids
        "make-up" => Look {
            zoom: 1.4,
            aim: [0.0, -0.018],
            ..base
        },
        _ => base,
    }
}

/// What a picture of a face shows: everything but builds and clothes.
#[must_use]
pub fn subject(kind: &str, name: &str) -> Option<(FaceDraft, FaceMuscles)> {
    let mut d = FaceDraft::default();
    let mut m = shot(kind).muscles;
    match kind {
        "person" => d = FaceDraft::of(name)?,
        "hair" => {
            let style = hair_styles().find(|h| hair_name(*h) == name)?;
            // Short cuts are shown on a man.
            if matches!(
                name,
                "short"
                    | "textured-crop"
                    | "side-part"
                    | "quiff"
                    | "slick-back"
                    | "crew-cut"
                    | "curly-top"
                    | "flow"
                    | "swept-back"
                    | "middle-part"
                    | "tousled"
                    | "caesar"
                    | "buzz-fade"
                    | "buzz"
                    | "none"
            ) {
                d = FaceDraft::of("Mateo")?;
            }
            d.looks.hair = Some(style);
        }
        "teeth" | "make-up" => {
            let area = if kind == "teeth" {
                LookArea::Teeth
            } else {
                LookArea::MakeUp
            };
            LOOK_PRESETS
                .iter()
                .find(|p| p.area == area && p.name == name)?
                .put_on(&mut d.looks);
        }
        "feeling" => {
            m = Expression::ALL
                .into_iter()
                .find(|e| e.name() == name)?
                .muscles()
        }
        _ => return None,
    }
    Some((d, m))
}

/// Which nine a picture for "Surprise me" belongs to: `like 18 4` is of `18`.
fn set_of(key: &str) -> Option<&str> {
    key.strip_prefix("like ")?.split(' ').next()
}

type Job = (String, FaceDraft, Look);

/// Every small picture, by kind and name.
pub struct Cards {
    at: HashMap<String, (TextureId, Rect)>,
    /// Kept so that their textures stay.
    kept: HashMap<String, egui::TextureHandle>,
    /// How many pictures are still to come under each name.
    asked: HashMap<String, u8>,
    ask: Sender<Job>,
    /// Nobody waits for the finished pictures of "Surprise me" any more.
    enough: Arc<AtomicBool>,
    drawn: Receiver<(String, Result<Picture, String>)>,
}

impl std::fmt::Debug for Cards {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cards")
            .field("pictures", &self.at.len())
            .finish_non_exhaustive()
    }
}

impl Cards {
    pub fn open(ctx: &egui::Context) -> Self {
        let (ask, asked) = channel::<Job>();
        let (send, drawn) = channel();
        let wake = ctx.clone();
        let enough = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&enough);
        std::thread::spawn(move || {
            let mut studio = None;
            let mut waiting: VecDeque<Job> = VecDeque::new();
            loop {
                if waiting.is_empty() {
                    let Ok(job) = asked.recv() else {
                        return;
                    };
                    waiting.push_back(job);
                }
                waiting.extend(asked.try_iter());
                // Nine that were shuffled away need no more pictures.
                let newest = waiting
                    .iter()
                    .rev()
                    .find_map(|j| set_of(&j.0))
                    .map(str::to_owned);
                waiting.retain(|j| set_of(&j.0).is_none_or(|s| Some(s) == newest.as_deref()));
                if stop.load(Ordering::Relaxed) {
                    waiting.retain(|j| !(j.2.fine && set_of(&j.0).is_some()));
                }
                let next = waiting.iter().position(|j| !j.2.fine).unwrap_or(0);
                let Some((key, draft, look)) = waiting.remove(next) else {
                    continue;
                };
                let studio = studio.get_or_insert_with(|| FaceStudio::new(crate::finest_head()));
                let made = studio.draw(&draft, &look).map_err(|e| e.to_string());
                if send.send((key, made)).is_err() {
                    return;
                }
                wake.request_repaint();
            }
        });
        let mut all = Self {
            at: HashMap::new(),
            kept: HashMap::new(),
            asked: HashMap::new(),
            ask,
            enough,
            drawn,
        };
        for (kind, jpg, names) in SHEETS {
            let Ok(img) = image::load_from_memory(jpg) else {
                continue;
            };
            let img = img.to_rgb8();
            let size = [img.width() as usize, img.height() as usize];
            let t = ctx.load_texture(
                kind,
                egui::ColorImage::from_rgb(size, &img),
                egui::TextureOptions::LINEAR,
            );
            let [w, h] = cell(kind);
            let part = vec2(w as f32 / size[0] as f32, h as f32 / size[1] as f32);
            for (i, n) in names.lines().enumerate() {
                let p = pos2((i % ROW) as f32 * part.x, (i / ROW) as f32 * part.y);
                all.at.insert(
                    format!("{kind} {n}"),
                    (t.id(), Rect::from_min_size(p, part)),
                );
            }
            all.kept.insert(kind.into(), t);
        }
        all
    }

    /// A picture; one that is missing is drawn, and there later.
    pub fn get(&mut self, kind: &str, name: &str) -> Option<(TextureId, Rect)> {
        let key = format!("{kind} {name}");
        if let Some(at) = self.at.get(&key) {
            return Some(*at);
        }
        if !self.asked.contains_key(&key)
            && let Some((draft, muscles)) = subject(kind, name)
        {
            self.ask(
                key,
                &draft,
                Look {
                    muscles,
                    ..shot(kind)
                },
            );
        }
        None
    }

    /// Asks for a picture of anybody under a name of its own: a quick one, then
    /// a finished one once every quick one is there.
    pub fn ask(&mut self, key: String, draft: &FaceDraft, look: Look) {
        self.enough.store(false, Ordering::Relaxed);
        self.asked.insert(key.clone(), 2);
        for fine in [false, true] {
            // Fails only when the thread is gone, and the card then keeps waiting.
            let _ = self.ask.send((
                key.clone(),
                draft.clone(),
                Look {
                    fine,
                    ..look.clone()
                },
            ));
        }
    }

    /// The nine people are out of sight: the quick pictures of them will do.
    pub fn enough(&mut self) {
        if !self.enough.swap(true, Ordering::Relaxed) {
            self.asked
                .iter_mut()
                .filter(|(k, _)| set_of(k).is_some())
                .for_each(|(_, left)| *left = 0);
        }
    }

    /// Forgets pictures whose name begins so, to draw them anew.
    pub fn forget(&mut self, start: &str) {
        self.at.retain(|k, _| !k.starts_with(start));
        self.kept.retain(|k, _| !k.starts_with(start));
        self.asked.retain(|k, _| !k.starts_with(start));
    }

    /// A picture asked for with [`Self::ask`].
    #[must_use]
    pub fn found(&self, key: &str) -> Option<(TextureId, Rect)> {
        self.at.get(key).copied()
    }

    /// Takes in what was drawn since.
    pub fn take(&mut self, ctx: &egui::Context) {
        for (key, made) in self.drawn.try_iter() {
            let Ok(p) = made else {
                continue;
            };
            // Not one that was forgotten meanwhile.
            let Some(left) = self.asked.get_mut(&key) else {
                continue;
            };
            *left = left.saturating_sub(1);
            let t = ctx.load_texture(
                &key,
                egui::ColorImage::from_rgb([p.width, p.height], &p.rgb),
                egui::TextureOptions::LINEAR,
            );
            self.at.insert(
                key.clone(),
                (
                    t.id(),
                    Rect::from_min_size(egui::Pos2::ZERO, Vec2::splat(1.0)),
                ),
            );
            self.kept.insert(key, t);
        }
    }

    /// Nothing is being drawn.
    #[must_use]
    pub fn idle(&self) -> bool {
        self.asked.values().all(|left| *left == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::io::Cursor;

    #[test]
    fn every_sheet_matches_its_grid_and_has_unique_names() {
        for (kind, jpg, names) in SHEETS {
            let lines: Vec<&str> = names.lines().collect();
            let unique: HashSet<&str> = lines.iter().copied().collect();
            assert_eq!(
                unique.len(),
                lines.len(),
                "{kind}.txt has duplicate names"
            );
            let reader =
                image::ImageReader::with_format(Cursor::new(jpg), image::ImageFormat::Jpeg);
            let (w, h) = reader
                .into_dimensions()
                .unwrap_or_else(|e| panic!("{kind}.jpg header unreadable: {e}"));
            let [cw, ch] = cell(kind);
            let expected = (
                (cw * ROW.min(lines.len())) as u32,
                (ch * lines.len().div_ceil(ROW)) as u32,
            );
            assert_eq!(
                (w, h),
                expected,
                "{kind}.jpg is {w}x{h}, expected {}x{} for {} entries in {kind}.txt",
                expected.0,
                expected.1,
                lines.len()
            );
        }
    }
}
