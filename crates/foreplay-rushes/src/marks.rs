// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What a person marked in a film: which animal, which pictures, which points.

use crate::film::Square;
use foreplay_nature::FeedingHeadSpots;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// How the animal gets about, which says what points are asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Bird,
    /// Seen from the side when it beats up and down, from above when it beats
    /// to the sides.
    Swimmer,
    /// A feeding head pulling food or opening its jaws.
    Head,
}

/// A point to mark.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub name: &'static str,
    /// What to click on.
    pub hint: &'static str,
    /// The point it hangs on. Marks near an edge are looked for a little
    /// towards it, where there is animal and not water.
    pub on: Option<usize>,
    pub colour: [u8; 3],
}

const fn spot(name: &'static str, hint: &'static str, on: Option<usize>, colour: [u8; 3]) -> Spot {
    Spot {
        name,
        hint,
        on,
        colour,
    }
}

/// The points of a bird. Left and right are the bird's own.
pub const BIRD: [Spot; 9] = [
    spot("bill", "tip of the bill", Some(1), [255, 70, 60]),
    spot(
        "eye",
        "the eye, or the middle of the head",
        Some(8),
        [255, 160, 40],
    ),
    spot(
        "left shoulder",
        "where its left wing leaves the body",
        Some(8),
        [90, 200, 255],
    ),
    spot(
        "left wrist",
        "the bend at the front of its left wing",
        Some(2),
        [40, 130, 255],
    ),
    spot(
        "left tip",
        "the end of its longest left feather",
        Some(3),
        [150, 110, 255],
    ),
    spot(
        "right shoulder",
        "where its right wing leaves the body",
        Some(8),
        [150, 240, 120],
    ),
    spot(
        "right wrist",
        "the bend at the front of its right wing",
        Some(5),
        [40, 210, 90],
    ),
    spot(
        "right tip",
        "the end of its longest right feather",
        Some(6),
        [250, 230, 40],
    ),
    spot("tail", "the end of the tail", None, [255, 120, 220]),
];

/// The points of a swimmer along its middle, from front to back, by their
/// numbers in [`SWIMMER`].
pub const MIDDLE: [usize; 7] = [0, 1, 2, 3, 6, 4, 5];

/// The points of a swimmer.
pub const SWIMMER: [Spot; 10] = [
    spot("snout", "tip of the snout", Some(1), [255, 70, 60]),
    spot(
        "eye",
        "the eye, or the middle of the head",
        Some(2),
        [255, 160, 40],
    ),
    spot(
        "chest",
        "middle of the body at the front fins",
        Some(3),
        [250, 230, 40],
    ),
    spot(
        "back",
        "middle of the body at the back fin",
        Some(2),
        [40, 210, 90],
    ),
    spot(
        "stock",
        "middle of the thin part before the tail",
        Some(3),
        [90, 200, 255],
    ),
    spot(
        "tail",
        "middle of the tail, where it forks",
        Some(4),
        [150, 110, 255],
    ),
    // These help, but are not needed: with the last two it is known best how
    // far the animal is turned away.
    spot(
        "loin",
        "middle of the body, halfway from the back fin to the thin part",
        Some(3),
        [255, 120, 220],
    ),
    spot(
        "fin tip",
        "tip of the back fin; from above, leave it out",
        Some(8),
        [200, 200, 200],
    ),
    spot(
        "fin foot",
        "where the front edge of the back fin meets the back",
        Some(3),
        [190, 140, 90],
    ),
    spot(
        "belly",
        "edge of the belly, straight across the body from the fin foot",
        Some(3),
        [120, 255, 200],
    ),
];

/// The points of a feeding head, reusing [`FeedingHeadSpots::NAMES`].
pub const HEAD: [Spot; 6] = [
    spot(
        FeedingHeadSpots::NAMES[0],
        "fixed reference on the body, carcass, or ground",
        None,
        [200, 200, 200],
    ),
    spot(
        FeedingHeadSpots::NAMES[1],
        "where the neck meets the shoulders or body",
        Some(0),
        [40, 210, 90],
    ),
    spot(
        FeedingHeadSpots::NAMES[2],
        "middle of the head or the jaw hinge",
        Some(1),
        [255, 160, 40],
    ),
    spot(
        FeedingHeadSpots::NAMES[3],
        "tip of the upper jaw or bill",
        Some(2),
        [255, 70, 60],
    ),
    spot(
        FeedingHeadSpots::NAMES[4],
        "tip of the lower jaw or bill",
        Some(2),
        [90, 200, 255],
    ),
    spot(
        FeedingHeadSpots::NAMES[5],
        "where the mouth or bill grips the food",
        Some(2),
        [250, 230, 40],
    ),
];

impl Kind {
    #[must_use]
    pub fn spots(self) -> &'static [Spot] {
        match self {
            Self::Bird => &BIRD,
            Self::Swimmer => &SWIMMER,
            Self::Head => &HEAD,
        }
    }
}

/// One film's marks, as they are saved beside it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Marks {
    pub film: PathBuf,
    /// What animal it is, in words: it names the result.
    pub animal: String,
    #[serde(default)]
    pub kind: Kind,
    /// First and last picture to follow it through.
    pub from: usize,
    pub to: usize,
    /// How many times slower than life the film plays, if anybody knows.
    #[serde(default)]
    pub slower: Option<f32>,
    /// By picture, by name of the point: where it is, in pixels of the film.
    #[serde(default)]
    pub marks: BTreeMap<usize, BTreeMap<String, [f32; 2]>>,
}

impl Marks {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut m: Self =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if m.film.is_relative() {
            m.film = path.parent().unwrap_or(Path::new("")).join(&m.film);
        }
        m.check()?;
        Ok(m)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn check(&self) -> Result<(), String> {
        let spots = self.kind.spots();
        for (n, m) in &self.marks {
            if let Some(odd) = m.keys().find(|k| !spots.iter().any(|s| s.name == *k)) {
                let all: Vec<_> = spots.iter().map(|s| s.name).collect();
                return Err(format!(
                    "picture {n} marks \"{odd}\"; the points are {}",
                    all.join(", ")
                ));
            }
            if !(self.from..=self.to).contains(n) {
                return Err(format!(
                    "picture {n} is marked but lies outside {} to {}",
                    self.from, self.to
                ));
            }
        }
        Ok(())
    }

    /// The pictures a point is marked in, in order, and where.
    #[must_use]
    pub fn of(&self, spot: usize) -> Vec<(usize, [f32; 2])> {
        let name = self.kind.spots()[spot].name;
        self.marks
            .iter()
            .filter_map(|(n, m)| Some((*n, *m.get(name)?)))
            .collect()
    }

    /// The square to look at in each picture from `from` to `to`: around the
    /// marks, gliding from one marked picture to the next, with room for what
    /// the animal does in between.
    pub fn squares(&self) -> Result<Vec<Square>, String> {
        // Middle and reach of what is marked. A picture with a point or two
        // says too little about how large the animal is.
        let most = self.marks.values().map(BTreeMap::len).max().unwrap_or(0);
        let boxes: Vec<(usize, [f32; 2], f32)> = self
            .marks
            .iter()
            .filter(|(_, m)| m.len() * 3 >= most * 2 && !m.is_empty())
            .map(|(n, m)| {
                let edge = |k: usize, f: fn(f32, f32) -> f32| {
                    m.values().map(|p| p[k]).reduce(f).unwrap_or(0.0)
                };
                let (x0, x1) = (edge(0, f32::min), edge(0, f32::max));
                let (y0, y1) = (edge(1, f32::min), edge(1, f32::max));
                (
                    *n,
                    [0.5 * (x0 + x1), 0.5 * (y0 + y1)],
                    (x1 - x0).max(y1 - y0),
                )
            })
            .collect();
        if boxes.is_empty() {
            return Err("nothing is marked yet".into());
        }
        Ok((self.from..=self.to)
            .map(|n| {
                let after = boxes.partition_point(|b| b.0 < n);
                let a = &boxes[after.saturating_sub(1)];
                let b = &boxes[after.min(boxes.len() - 1)];
                let t = if b.0 > a.0 {
                    (n as f32 - a.0 as f32).max(0.0) / (b.0 - a.0) as f32
                } else {
                    0.0
                };
                let mid: [f32; 2] = std::array::from_fn(|k| a.1[k] + (b.1[k] - a.1[k]) * t);
                // As large as any near it, so that a wing that opens has room.
                let far = |n: usize| {
                    boxes[n.saturating_sub(2)..(n + 2).min(boxes.len())]
                        .iter()
                        .map(|b| b.2)
                        .fold(0.0, f32::max)
                };
                let side = (1.3 * far(after)).max(96.0);
                Square {
                    left: mid[0] - 0.5 * side,
                    top: mid[1] - 0.5 * side,
                    side,
                }
            })
            .collect())
    }
}
