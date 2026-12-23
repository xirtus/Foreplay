// SPDX-License-Identifier: MPL-2.0
//! What a cave is asked to be. Lengths in metres, y is up.

use bevy_math::{Vec2, Vec3};
use foreplay_quarry::Lithology;

/// How the hollow was made. It sets the shape of the walls and what grows on them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CaveKind {
    /// Limestone dissolved by water: domed rooms, tubes with a canyon cut below, dripstone.
    Karst,
    /// The pipe a lava river left: a smooth arch with benches, a cracked lining, a ropy floor.
    LavaTube,
    /// A sandstone slot cut by floods, usually open to the sky.
    Slot,
    /// A tunnel cut by hand: an arch with tool marks, and what the miners left ([`Works`]).
    Hewn,
}

/// A place on a route: a point of the floor and the room wanted around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stop {
    pub at: Vec3,
    pub half_width: f32,
    pub height: f32,
}

impl Stop {
    #[must_use]
    pub fn new(at: Vec3, half_width: f32, height: f32) -> Self {
        Self {
            at,
            half_width,
            height,
        }
    }
}

/// A still pool, fed over rimstone terraces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pool {
    /// Middle, from the middle of the room.
    pub offset: Vec2,
    pub radius: f32,
    /// From the room's floor to the bed.
    pub depth: f32,
    /// Rimstone steps on the way down, 0 for a plain bank.
    pub terraces: u32,
}

/// A chamber: `at` is the middle of its floor, `size` its full width, height and length.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Room {
    pub at: Vec3,
    pub size: Vec3,
    pub pool: Option<Pool>,
}

/// A hole from a ceiling up to the surface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shaft {
    pub at: Vec3,
    pub radius: f32,
}

/// The body that has to get through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Walker {
    pub half_width: f32,
    pub height: f32,
    /// Highest step it takes.
    pub step: f32,
}

/// One rock layer of the land around, so a cave shows the beds that the cliffs above it show.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// Height of its bottom, metres from the world's origin along the beds' upward normal.
    pub base: f32,
    /// 0 soft .. 1 hard. Soft layers wear back.
    pub hard: f32,
}

/// What miners left in a [`CaveKind::Hewn`] tunnel. Zero leaves a thing out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Works {
    /// Metres from one timber set (two posts and a cap) to the next.
    pub sets: f32,
    /// Metres between the rails.
    pub gauge: f32,
    /// Depth of the drain along the right-hand wall. Water stands in it.
    pub drain: f32,
}

/// A cave to cook.
#[derive(Clone, Debug, PartialEq)]
pub struct CaveSpec {
    pub seed: u64,
    pub kind: CaveKind,
    pub rock: Lithology,
    /// Routes through the cave. All of them are kept clear for the walker.
    pub routes: Vec<Vec<Stop>>,
    pub rooms: Vec<Room>,
    pub shafts: Vec<Shaft>,
    pub walker: Walker,
    /// Edge of a grid cell: 0.10 for a game, 0.05 for a hero room.
    pub cell: f32,
    /// Usual thickness of a bed.
    pub bed: f32,
    /// The beds' upward normal. (0, 1, 0) lies flat.
    pub bed_up: Vec3,
    /// Layers of the land, lowest first. The last one goes on up. Empty makes them from the seed.
    pub layers: Vec<Layer>,
    /// Share of the rock that broke along its joints instead of wearing smooth, 0..1.
    pub breakdown: f32,
    /// How much the ceiling drips and how long it has: 0 dry, 1 crowded with dripstone.
    pub drip: f32,
    /// Loose stones on the floor, 0..1.
    pub rubble: f32,
    /// How far the floor rises and dips, metres: banks of clay, dips, rills and slabs. No cave
    /// floor is flat. The walker's step still holds everywhere on the route.
    pub swell: f32,
    /// Triangles spent on dripstone: 1 bears a look from arm's length in a still picture, 0.2
    /// suits a game that draws a whole cave at once.
    pub fine: f32,
    /// Levels of detail of the walls, finest included.
    pub levels: u32,
    pub works: Works,
    /// Share of a [`CaveKind::Hewn`] tunnel that was blasted and not cut with picks: 0 is a
    /// smooth arch, 1 is broken faces with half drill holes all the way, and between them the
    /// tunnel changes from one to the other in stretches.
    pub blasted: f32,
}

impl CaveSpec {
    /// Usual settings for a kind of cave, with no route yet.
    #[must_use]
    pub fn new(kind: CaveKind, seed: u64) -> Self {
        let (rock, bed, breakdown, drip, rubble, swell) = match kind {
            CaveKind::Karst => (Lithology::Limestone, 0.55, 0.45, 0.6, 0.5, 0.42),
            CaveKind::LavaTube => (Lithology::Basalt, 0.60, 0.45, 0.0, 0.5, 0.36),
            CaveKind::Slot => (Lithology::Sandstone, 0.40, 0.0, 0.0, 0.12, 0.30),
            CaveKind::Hewn => (Lithology::Granite, 0.80, 0.0, 0.0, 0.35, 0.13),
        };
        Self {
            seed,
            kind,
            rock,
            routes: Vec::new(),
            rooms: Vec::new(),
            shafts: Vec::new(),
            walker: Walker {
                half_width: 0.45,
                height: 1.95,
                step: 0.40,
            },
            cell: 0.10,
            bed,
            bed_up: Vec3::new(0.10, 1.0, -0.06),
            layers: Vec::new(),
            breakdown,
            drip,
            rubble,
            swell,
            fine: 1.0,
            levels: 3,
            blasted: 0.0,
            works: if kind == CaveKind::Hewn {
                Works {
                    sets: 2.1,
                    gauge: 0.60,
                    drain: 0.0,
                }
            } else {
                Works {
                    sets: 0.0,
                    gauge: 0.0,
                    drain: 0.0,
                }
            },
        }
    }

    /// A tunnel that was drilled and blasted, with muck along one wall and a drain by the other.
    #[must_use]
    pub fn blasted(seed: u64) -> Self {
        let mut s = Self::new(CaveKind::Hewn, seed);
        s.blasted = 1.0;
        s.rubble = 0.70;
        s.swell = 0.18;
        s.works.drain = 0.16;
        s
    }

    /// # Errors
    /// When something is missing, not finite or out of its range.
    pub fn check(&self) -> Result<(), String> {
        let ok = |name: &str, v: f32, a: f32, b: f32| {
            if (a..=b).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} must be {a} to {b}, not {v}"))
            }
        };
        if self.routes.is_empty() || self.routes.len() > 64 {
            return Err("a cave needs 1 to 64 routes".into());
        }
        for r in &self.routes {
            if r.len() < 2 || r.len() > 256 {
                return Err("a route needs 2 to 256 stops".into());
            }
            for s in r {
                ok("stop", s.at.abs().max_element(), 0.0, 1.0e5)?;
                ok("half width", s.half_width, self.walker.half_width, 60.0)?;
                ok("height", s.height, self.walker.height, 120.0)?;
            }
            for w in r.windows(2) {
                let d = w[1].at - w[0].at;
                if d.x * d.x + d.z * d.z < 0.01 {
                    return Err("stops of a route must be 0.1 m apart along the ground".into());
                }
            }
        }
        if self.rooms.len() > 64 || self.shafts.len() > 64 {
            return Err("a cave holds up to 64 rooms and 64 shafts".into());
        }
        for r in &self.rooms {
            ok("room", r.at.abs().max_element(), 0.0, 1.0e5)?;
            ok("room size", r.size.min_element(), 1.0, 200.0)?;
            ok("room size", r.size.max_element(), 1.0, 200.0)?;
            if let Some(p) = r.pool {
                ok("pool offset", p.offset.abs().max_element(), 0.0, 200.0)?;
                ok("pool radius", p.radius, 0.3, 100.0)?;
                ok("pool depth", p.depth, 0.05, 20.0)?;
                ok("terraces", p.terraces as f32, 0.0, 12.0)?;
            }
        }
        for s in &self.shafts {
            ok("shaft", s.at.abs().max_element(), 0.0, 1.0e5)?;
            ok("shaft radius", s.radius, 0.2, 50.0)?;
        }
        ok("walker half width", self.walker.half_width, 0.1, 10.0)?;
        ok("walker height", self.walker.height, 0.3, 30.0)?;
        ok("walker step", self.walker.step, 0.02, 2.0)?;
        ok("cell", self.cell, 0.01, 2.0)?;
        ok("bed", self.bed, 0.05, 20.0)?;
        ok("bed_up", self.bed_up.length(), 0.1, 10.0)?;
        ok("bed_up.y", self.bed_up.normalize_or_zero().y, 0.3, 1.0)?;
        if self.layers.len() > 4096 {
            return Err("a cave takes up to 4096 layers".into());
        }
        for l in &self.layers {
            ok("layer base", l.base, -1.0e5, 1.0e5)?;
            ok("layer hardness", l.hard, 0.0, 1.0)?;
        }
        if self.layers.windows(2).any(|w| w[1].base <= w[0].base) {
            return Err("layers must rise".into());
        }
        ok("breakdown", self.breakdown, 0.0, 1.0)?;
        ok("drip", self.drip, 0.0, 1.0)?;
        ok("rubble", self.rubble, 0.0, 1.0)?;
        ok("swell", self.swell, 0.0, 1.5)?;
        ok("fine", self.fine, 0.05, 2.0)?;
        let w = &self.works;
        if w.sets != 0.0 {
            ok("space between timber sets", w.sets, 0.6, 20.0)?;
        }
        if w.gauge != 0.0 {
            ok("gauge", w.gauge, 0.3, 2.0)?;
        }
        ok("blasted", self.blasted, 0.0, 1.0)?;
        ok("drain", w.drain, 0.0, 1.0)?;
        ok("levels", self.levels as f32, 1.0, 5.0)
    }
}
