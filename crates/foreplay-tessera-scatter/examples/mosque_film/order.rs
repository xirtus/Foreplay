// SPDX-License-Identifier: MPL-2.0
//! When each piece of the mosque is laid, and the way it comes.
//!
//! Stone and brick go up in every part of the building at once, each part course by course and
//! round its middle, so that piers stand before their arches and the drum before the dome. The
//! skins follow: tiles and glass a little after the wall behind them, the lead when the brickwork
//! of its part is closed, the painted plaster under it, the gilt finials last.

use std::f32::consts::TAU;

use bevy_math::{Mat3, Quat, Vec3};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::mosque_ottoman::SuleymaniyeSpec;
use foreplay_tessera_scatter::ScatterInstance;

pub const LENGTH: f32 = 30.0;

/// Parts that rise side by side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// Great piers, arches, half domes and the dome.
    Core,
    /// Outer walls and side domes of the hall.
    Hall,
    Court,
    /// Beside the hall, then at the far corners of the court.
    Minaret(u8),
}

impl Part {
    const ALL: [Self; 7] = [Self::Core, Self::Hall, Self::Court, Self::Minaret(0), Self::Minaret(1), Self::Minaret(2), Self::Minaret(3)];

    /// First and last second of its masonry, and of its lead.
    fn times(self) -> [f32; 4] {
        match self {
            Self::Core => [0.4, 19.0, 18.6, 22.6],
            Self::Hall => [1.6, 14.5, 14.8, 18.8],
            Self::Court => [2.4, 13.5, 13.8, 17.6],
            Self::Minaret(k) => {
                let k = f32::from(k);
                [3.0 + 0.7 * k, 19.5 + 0.5 * k, 19.8 + 0.5 * k, 21.6 + 0.5 * k]
            }
        }
    }
}

/// One piece on its way.
#[derive(Clone, Copy, Debug)]
pub struct Piece {
    mid: Vec3,
    start: f32,
    takes: f32,
    /// Where it comes from, seen from its place, and how it is turned there.
    from: Vec3,
    turn: Quat,
}

pub fn smooth(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn own(i: u32) -> f32 {
    crate::ground::own(i) as f32
}

/// The plan for all pieces of `m`, in their order.
pub fn plan(m: &BuildingModel, s: &SuleymaniyeSpec) -> Vec<Piece> {
    let u = (s.dome / 26.5) as f32;
    let (hx, hz) = (s.court.x as f32 * 0.5 + 2.4 * u, s.hall.y as f32 * 0.5 + 2.2 * u);
    let towers = [(-hx, hz + 2.2 * u), (hx, hz + 2.2 * u), (hx, hz + s.court.y as f32 - 0.8 * u), (-hx, hz + s.court.y as f32 - 0.8 * u)];
    let mids: Vec<Vec3> = m
        .pieces
        .iter()
        .map(|p| {
            let shape = &m.shapes[p.shape as usize];
            let c = ((shape.lo + shape.hi) * 0.5).as_vec3();
            Vec3::from([0, 1, 2].map(|r| p.m[r][0] * c.x + p.m[r][1] * c.y + p.m[r][2] * c.z + p.m[r][3]))
        })
        .collect();
    let core = s.dome as f32 * 0.5 + 5.0 * u;
    let part = |p: Vec3| {
        if let Some(k) = towers.iter().position(|t| (p.x - t.0).hypot(p.z - t.1) < 3.9 * u) {
            Part::Minaret(k as u8)
        } else if p.z > hz {
            Part::Court
        } else if p.x.abs() < core {
            Part::Core
        } else {
            Part::Hall
        }
    };
    // course by course, winding up round the middle of the part
    let key = |q: Part, p: Vec3| {
        let (c, pitch) = match q {
            Part::Minaret(k) => (Vec3::new(towers[k as usize].0, 0.0, towers[k as usize].1), 4.5),
            Part::Court => (Vec3::new(0.0, 0.0, hz + s.court.y as f32 * 0.5), 2.6),
            _ => (Vec3::ZERO, 4.0),
        };
        let a = (p.x - c.x).atan2(p.z - c.z) / TAU + 0.5;
        p.y + pitch * a
    };
    let skin = |s: Stuff| matches!(s, Stuff::Plaster | Stuff::GlazedTile | Stuff::StainedGlass | Stuff::Glass | Stuff::Bronze | Stuff::WroughtIron | Stuff::Cloth | Stuff::Paving | Stuff::Water | Stuff::Dark);
    let stuff = |i: usize| m.shapes[m.pieces[i].shape as usize].stuff;
    let mut out = vec![Piece { mid: Vec3::ZERO, start: 0.0, takes: 1.0, from: Vec3::ZERO, turn: Quat::IDENTITY }; mids.len()];
    for q in Part::ALL {
        let mine: Vec<usize> = (0..mids.len()).filter(|i| part(mids[*i]) == q).collect();
        let [a, b, c, d] = q.times();
        let mut wall: Vec<f32> = mine.iter().filter(|i| !skin(stuff(**i)) && !matches!(stuff(**i), Stuff::Lead | Stuff::Gilt)).map(|i| key(q, mids[*i])).collect();
        wall.sort_by(f32::total_cmp);
        let (Some(lo), Some(hi)) = (wall.first().copied(), wall.last().copied()) else { continue };
        // half by height and half by the number of pieces: thick courses take their time
        let high = if matches!(q, Part::Minaret(_)) { 0.8 } else { 0.55 };
        let laid = |y: f32| {
            let rank = wall.partition_point(|w| *w < y) as f32 / wall.len() as f32;
            a + (b - a) * (high * ((y - lo) / (hi - lo)).clamp(0.0, 1.0) + (1.0 - high) * rank)
        };
        let lead = mine.iter().filter(|i| stuff(**i) == Stuff::Lead).map(|i| key(q, mids[*i])).fold((f32::MAX, f32::MIN), |(l, h), y| (l.min(y), h.max(y)));
        for i in mine {
            let (p, seed) = (mids[i], i as u32);
            let y = key(q, p);
            let jitter = 0.22 * own(seed * 7 + 1);
            let start = match stuff(i) {
                Stuff::Lead => (c + (d - c) * ((y - lead.0) / (lead.1 - lead.0).max(0.1))).max(laid(y) + 1.6),
                Stuff::Gilt => (d + 0.3).max(laid(y) + 2.0),
                // lamps hang from the dome
                Stuff::Bronze | Stuff::StainedGlass if q == Part::Hall => d.max(laid(y) + 1.8),
                Stuff::Bronze | Stuff::StainedGlass | Stuff::WroughtIron if q == Part::Core => d.max(laid(y) + 1.8),
                // the painters come when the roof is on
                Stuff::Plaster => (d - 0.8).max(laid(y) + 1.8),
                s if skin(s) => laid(y) + 1.8,
                _ => laid(y),
            } + jitter;
            // let down from above and a little outside, turned as it hangs in its rope
            let out_ = Vec3::new(p.x, 0.0, p.z - 14.0).normalize_or(Vec3::Z);
            let side = Vec3::Y.cross(out_);
            let from = out_ * (1.0 + 3.5 * own(seed * 7 + 2)) + side * (own(seed * 7 + 3) - 0.5) * 3.0 + Vec3::Y * (3.5 + 5.0 * own(seed * 7 + 4));
            let turn = Quat::from_rotation_y((own(seed * 7 + 5) - 0.5) * 1.6) * Quat::from_rotation_x((own(seed * 7 + 6) - 0.5) * 0.5);
            out[i] = Piece { mid: p, start, takes: 0.70 + 0.30 * own(seed * 7 + 6), from, turn };
        }
    }
    out
}

impl Piece {
    /// Where it is at film time `t`; `home` is its place in the finished building.
    pub fn at(&self, home: &ScatterInstance, t: f32) -> ScatterInstance {
        let mut o = *home;
        let x = (t - self.start) / self.takes;
        if x >= 1.0 {
            return o;
        }
        if x <= 0.0 {
            o.m[1][3] = -5000.0;
            return o;
        }
        // leaves quickly and arrives softly, the last bit from straight above
        let e = 1.0 - (1.0 - smooth(x)).powf(1.7);
        let over = Vec3::Y * 1.3;
        let d = self.from.lerp(over, e).lerp(over.lerp(Vec3::ZERO, e), e);
        let turn = Mat3::from_quat(self.turn.slerp(Quat::IDENTITY, smooth(x * 1.25)));
        let size = smooth(x * 5.0).max(0.02);
        let ax = [0, 1, 2].map(|c| turn * Vec3::new(home.m[0][c], home.m[1][c], home.m[2][c]) * size);
        let at = Vec3::new(home.m[0][3], home.m[1][3], home.m[2][3]);
        let at = self.mid + turn * (at - self.mid) * size + d;
        for r in 0..3 {
            o.m[r] = [ax[0][r], ax[1][r], ax[2][r], at[r]];
        }
        o
    }
}
