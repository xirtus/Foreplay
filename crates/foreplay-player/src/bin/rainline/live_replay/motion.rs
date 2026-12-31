// SPDX-License-Identifier: MPL-2.0

use std::{
    error::Error,
    path::Path,
    time::{Duration, Instant},
};

use bevy_math::Vec2;
use serde_json::{Value, json};

use super::{CAPTURE_TIME, support};
use crate::rainline::{
    View,
    graphics::Graphics,
    live_reach::{Authoring, Publication, ReachChange},
};

pub(super) const FPS: u32 = 24;
pub(super) const SIZE: [u32; 2] = [960, 600];
pub(super) const FRAME_PERIOD: Duration = Duration::from_nanos(1_000_000_000 / FPS as u64);

pub(super) struct Take<'a> {
    pub output: &'a Path,
    pub view: View,
    pub support_probes: [Vec2; 2],
    pub frames: Vec<Value>,
    pub water_tick: u64,
    pub runoff: Option<([u32; 2], f64)>,
}

impl Take<'_> {
    pub(super) fn frame(
        &mut self,
        graphics: &mut Graphics,
        link: &Authoring,
        phase: &str,
        publication: Option<&Publication>,
        publication_water_tick: Option<u64>,
    ) -> Result<(), Box<dyn Error>> {
        if let Some(publication) = publication {
            graphics.publish_reach(publication);
            self.runoff = None;
            self.water_tick = match &publication.change {
                ReachChange::Rock(edit) => edit.creek.tick,
                ReachChange::Ditch(edit) => {
                    self.runoff = Some((edit.creek.new_cell, edit.creek.new_accepted_m3));
                    edit.creek.tick
                }
                ReachChange::Reload(_) => {
                    publication_water_tick.ok_or("unknown restored water tick")?
                }
                _ => return Err("unexpected authoring publication in motion capture".into()),
            };
        } else if let Some(water) = link.refreshed_water() {
            graphics.publish_water(&water.mesh, &water.lips, &water.bank_film);
            self.water_tick = water.tick;
            self.runoff = water
                .runoff
                .map(|sample| (sample.owned_cell, sample.accepted_m3));
        }

        let frame = self.frames.len();
        let time = CAPTURE_TIME + frame as f32 / FPS as f32;
        graphics
            .capture(self.view, time)?
            .save(self.output.join(format!("frames/frame-{frame:04}.png")))?;
        self.frames.push(json!({
            "frame": frame,
            "phase": phase,
            "tick": link.tick(),
            "rendered_water_tick": self.water_tick,
            "revision": link.revision(),
            "runoff": self.runoff.map(|(cell, accepted_m3)| json!({ "cell": cell, "accepted_m3": accepted_m3 })),
            "support_origin_m": support(link, self.support_probes[0]),
            "support_destination_m": support(link, self.support_probes[1]),
        }));
        Ok(())
    }

    pub(super) fn motion(
        &mut self,
        graphics: &mut Graphics,
        link: &Authoring,
        phase: &str,
        frames: usize,
    ) -> Result<(), Box<dyn Error>> {
        for _ in 0..frames {
            let started = Instant::now();
            self.frame(graphics, link, phase, None, None)?;
            std::thread::sleep(FRAME_PERIOD.saturating_sub(started.elapsed()));
        }
        Ok(())
    }
}
