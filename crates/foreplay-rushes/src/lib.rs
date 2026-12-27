// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Rushes: from a video of an animal to its measured motion.

pub mod beat;
pub mod bird;
pub mod film;
pub mod fit;
pub mod head;
pub mod marks;
pub mod measure;
pub mod plane;
pub mod report;
pub mod swimmer;
pub mod tapir;
pub mod track;
pub mod weights;

use std::path::Path;

/// Does the whole work for one film of marks: looks, follows, measures. What it
/// has looked at it keeps, so that the next round is quick.
#[derive(Debug, Default)]
pub struct Work {
    net: Option<tapir::Net>,
    looks: track::Looks,
}

impl Work {
    pub fn go(
        &mut self,
        film: &film::Film,
        marks: &marks::Marks,
        tell: &dyn Fn(&str, f32),
    ) -> Result<measure::Measured, String> {
        let tracks = self.follow(film, marks, tell)?;
        tell("Working out the motion", 1.0);
        measure::measure(film, marks, tracks)
    }

    /// Only finds the points in every picture.
    pub fn follow(
        &mut self,
        film: &film::Film,
        marks: &marks::Marks,
        tell: &dyn Fn(&str, f32),
    ) -> Result<track::Tracks, String> {
        if self.net.is_none() {
            tell("Getting the tracker ready", 0.0);
            self.net = Some(tapir::Net::new(weights::load()?)?);
        }
        let Some(net) = &self.net else {
            return Err("no tracker".into());
        };
        self.looks.at(net, film, marks, &|n, all| {
            tell("Looking at the pictures", n as f32 / all as f32)
        })?;
        tell("Following the points", 1.0);
        Ok(self.looks.follow(net, marks))
    }
}

/// The same with the points followed before, as long as no mark has changed;
/// `kept` is where they are kept.
pub fn run(
    film: &film::Film,
    marks: &marks::Marks,
    kept: &Path,
    tell: &dyn Fn(&str, f32),
) -> Result<measure::Measured, String> {
    if let Some((m, tracks)) = std::fs::read(kept)
        .ok()
        .and_then(|b| serde_json::from_slice::<(marks::Marks, track::Tracks)>(&b).ok())
        && (&m.marks, m.from, m.to, m.kind) == (&marks.marks, marks.from, marks.to, marks.kind)
        && tracks.len() == marks.kind.spots().len()
    {
        return measure::measure(film, marks, tracks);
    }
    let tracks = Work::default().follow(film, marks, tell)?;
    let text = serde_json::to_vec(&(marks, &tracks)).map_err(|e| e.to_string())?;
    std::fs::write(kept, text).map_err(|e| format!("{}: {e}", kept.display()))?;
    measure::measure(film, marks, tracks)
}
