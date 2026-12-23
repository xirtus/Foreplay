// SPDX-License-Identifier: MPL-2.0
//! Writes a fall to disk, for programs that draw it with a renderer of their own.
//!
//! All files hold little-endian `f32`, metres, Y up.
//! - `poses.bin`: for each frame, for each piece of the source: 12 values, the rows of the 3x4
//!   matrix that brings the piece from where it stood to where it is, squeezed ones included. All
//!   zero: the piece is gone.
//! - `events.bin`: 10 values each: second, kind (0 joint gone, 1 pane shattered, 2 crushed,
//!   3 something landed), place, velocity (of a landing: just before it), how much (m2, m3, m3,
//!   kg stopped), stuff (1 brick, 2 plaster, concrete and stone, 3 wood, 4 glass, 0 others).

use crate::assembly::Material;
use crate::parts::Part;
use crate::wreck::{Event, Wreck};
use bevy_math::{Mat3, Vec3};
use std::io::{BufWriter, Result, Write};
use std::path::Path;

const STILL: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

/// Z up to Y up.
fn up(v: Vec3) -> Vec3 {
    Vec3::new(v.x, v.z, -v.y)
}

/// The files of one fall.
#[derive(Debug)]
pub struct Recorder {
    poses: BufWriter<std::fs::File>,
    events: BufWriter<std::fs::File>,
    rest: Vec<Part>,
    /// Number in the source of each part.
    from: Vec<u32>,
    frame: Vec<[f32; 12]>,
    pub frames: usize,
}

impl Recorder {
    /// `from` gives the number in the source of each part, of `pieces` in all; see
    /// [`crate::landmark::Landmark::from`]. Pieces without a part never move.
    ///
    /// # Errors
    /// When the folder cannot be written.
    pub fn new(dir: &Path, rest: Vec<Part>, from: Vec<u32>, pieces: usize) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let file = |n: &str| Ok::<_, std::io::Error>(BufWriter::new(std::fs::File::create(dir.join(n))?));
        Ok(Self { poses: file("poses.bin")?, events: file("events.bin")?, rest, from, frame: vec![STILL; pieces], frames: 0 })
    }

    /// Call after every step, before the events are cleared. `second` is the time of that step.
    ///
    /// # Errors
    /// When the disk is full.
    pub fn hear(&mut self, w: &Wreck, second: f32) -> Result<()> {
        for e in &w.events {
            let of = |i: u32| &w.parts[i as usize];
            let (kind, at, v, much, material) = match *e {
                Event::Crack { at, material, area } => (0.0, at, Vec3::ZERO, area, material),
                Event::Shatter { part, velocity } => (1.0, of(part).center, velocity, of(part).volume(), Material::Glass),
                Event::Crumble { part, velocity } => (2.0, of(part).center, velocity, of(part).volume(), of(part).material),
                Event::Ash { .. } => continue,
                // what only lies there is no news
                Event::Impact { velocity, mass, .. } if velocity.length_squared() < 1.0 || mass < 5.0 => continue,
                Event::Impact { at, material, velocity, mass, .. } => (3.0, at, velocity, mass, material),
            };
            let stuff = match material {
                Material::Brick => 1.0,
                Material::Drywall | Material::CeilingTile | Material::Concrete => 2.0,
                Material::Timber | Material::Oak | Material::Osb | Material::Laminate => 3.0,
                Material::Glass => 4.0,
                _ => 0.0,
            };
            let (at, v) = (up(at), up(v));
            for x in [second, kind, at.x, at.y, at.z, v.x, v.y, v.z, much, stuff] {
                self.events.write_all(&x.to_le_bytes())?;
            }
        }
        Ok(())
    }

    /// Writes where everything is now.
    ///
    /// # Errors
    /// When the disk is full.
    pub fn frame(&mut self, w: &Wreck) -> Result<()> {
        for (i, (now, then)) in w.parts.iter().zip(&self.rest).enumerate() {
            let m = &mut self.frame[self.from[i] as usize];
            if w.gone[i] {
                *m = [0.0; 12];
                continue;
            }
            let squeeze = Mat3::from_diagonal(now.half / then.half);
            let a = Mat3::from_quat(now.rotation) * squeeze * Mat3::from_quat(then.rotation).transpose();
            let t = up(now.center - a * then.center);
            // the same turn for vectors that are Y up
            let c = [Vec3::X, Vec3::Z, Vec3::NEG_Y].map(|v| up(a * v).to_array());
            *m = [c[0][0], c[1][0], c[2][0], t.x, c[0][1], c[1][1], c[2][1], t.y, c[0][2], c[1][2], c[2][2], t.z];
        }
        for m in &self.frame {
            for x in m {
                self.poses.write_all(&x.to_le_bytes())?;
            }
        }
        self.frames += 1;
        Ok(())
    }
}
