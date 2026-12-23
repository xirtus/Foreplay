// SPDX-License-Identifier: MPL-2.0
//! Streets, blocks and lots inside a district, and what stands on them.

use std::cell::RefCell;

use bevy_math::{DVec2, DVec3, Vec2, Vec3, Vec3Swizzles};
use foreplay_isla::town::{Draft, Site, Street, Use};
use foreplay_isla::{DISTRICTS, District, Isla, Quarter};
use foreplay_homestead::dress::{DressOptions, dress};
use foreplay_homestead::plan::{self, HouseBrief, HouseForm};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::city_paris::{HaussmannSpec, haussmann};
use foreplay_polyamour::landmark_set::landmark;
use foreplay_polyamour::morocco_riad::{RiadSpec, fes_riad};
use foreplay_polyamour::sf_victorian::{RowHouseSpec, RowStyle, row_house};
use foreplay_polyamour::skyline_kit::Mesher;

use crate::city::{self, mat};
use crate::house::{self, House, Scene, Shared};
use crate::kit::{Job, Kind, Kit, Loose, Skin, foot, make};
use crate::land::{LAND, unit};
use crate::lots::{self, Set};
use crate::render::Res;

/// Side of the squares a district's ground is laid in.
const CELL: f64 = 6.0;

/// Most triangles of a house that stands in many copies.
const LIGHT: usize = 85_000;

/// How the streets of a district lie.
struct Streets {
    /// Turn of the grid against the map.
    turn: f64,
    /// Length and depth of a block between its property lines.
    block: DVec2,
    /// Half width of the roadway, and width of the sidewalk.
    road: f64,
    walk: f64,
    /// Material of the roadway; sidewalks are concrete, or missing at width 0.
    paving: u32,
    /// Plants and dirt of the ground between the houses, as the land's material takes them.
    ground: [f64; 2],
    /// Free space between two houses, at least and at most.
    gap: [f64; 2],
    /// Property line to house front.
    setback: f64,
    /// Houses on the short sides of a block too.
    round: bool,
    /// Farthest a house stands out of line, radians.
    crooked: f64,
    /// Metres between street trees; 0 for none.
    trees: f64,
    /// Blocks farther than this from the middle line get the houses of the outskirts, with
    /// gardens; 0 for a district of one kind.
    core: f64,
}

/// A building with a place of its own in the district's frame, on open ground `clear` metres wide
/// round it.
struct Plot {
    id: &'static str,
    at: DVec2,
    /// Which way its front looks: quarter turns from the frame's v axis.
    turns: f64,
    clear: f64,
    /// Detail kept, metres.
    finest: f32,
    paved: bool,
}

/// The district's own axes: u along the streets, v across them.
struct Frame {
    middle: DVec2,
    turn: f64,
}

impl Frame {
    fn world(&self, p: DVec2) -> DVec2 {
        let (s, c) = self.turn.sin_cos();
        self.middle + DVec2::new(c, -s) * p.x + DVec2::new(s, c) * p.y
    }
}

/// Metres inside the built-up part of a district. Its edge is ragged where the town gives way to
/// the land; only Midtown fills its outline.
pub fn built(d: &District, p: Vec2) -> f32 {
    let wave = |x: f32, z: f32| (x + 1.7 * (z * 0.6).sin()).sin() * (z + 1.3 * (x * 0.7).cos()).cos();
    let rim = match d.quarter {
        Quarter::NewYork | Quarter::Farms => 0.0,
        _ => 26.0 * (1.0 + wave(p.x / 41.0, p.y / 47.0)) + 11.0 * (1.0 + wave(p.y / 19.0, p.x / 23.0)),
    };
    d.depth(p) - rim
}

fn high(isla: &Isla, p: DVec2) -> f64 {
    f64::from(isla.height(p.x as f32, p.y as f32))
}

struct Place<'a> {
    isla: &'a Isla,
    d: &'a District,
    f: Frame,
    st: Streets,
    /// Half length and depth of the area in the frame.
    half: DVec2,
    /// Boxes in the frame that streets and houses leave free.
    taken: Vec<(DVec2, DVec2)>,
    /// Level ground filled up under the large buildings: box, height and width of the bank.
    terraces: Vec<(DVec2, DVec2, f64, f64)>,
    /// Where every street and building is noted.
    book: &'a RefCell<Draft>,
}

impl Place<'_> {
    /// Metres inside the outline, and free of the island's own roads.
    fn free(&self, p: DVec2, edge: f64) -> bool {
        let w = self.f.world(p).as_vec2();
        let g = self.isla.map.height_field().world_to_grid(w).round().as_uvec2();
        f64::from(built(self.d, w)) > edge && self.isla.map.land.footprint.get_f32(g.x, g.y) < 0.03
    }
    fn open(&self, p: DVec2) -> bool {
        self.taken.iter().all(|(lo, hi)| p.cmplt(*lo).any() || p.cmpgt(*hi).any())
    }
    fn floor(&self, p: DVec2) -> f64 {
        let h = high(self.isla, self.f.world(p));
        self.terraces.iter().fold(h, |h, &(lo, hi, level, bank)| {
            let out = (lo - p).max(p - hi).max(DVec2::ZERO).length() / bank;
            if out >= 1.0 { h } else { h.max(h + (level - h) * (1.0 - out * out * (3.0 - 2.0 * out))) }
        })
    }
    /// Upwards from the floor, in the world.
    fn up(&self, p: DVec2) -> DVec3 {
        let (e, h) = (1.5, self.floor(p));
        let (u, v) = (self.floor(p + DVec2::X * e) - h, self.floor(p + DVec2::Y * e) - h);
        let (s, c) = self.f.turn.sin_cos();
        DVec3::new(-(c * u + s * v), e, s * u - c * v).normalize()
    }

    /// The ground under everything, a little below the streets.
    fn sheet(&self, s: &mut Scene, plots: &[(DVec2, DVec2, bool)]) {
        let n = (self.half / CELL).ceil().as_ivec2();
        for tj in 0..=(2 * n.y / 32) {
            for ti in 0..=(2 * n.x / 32) {
                let mut land = Mesher::default();
                let mut court = Mesher::default();
                for j in 0..32 {
                    for i in 0..32 {
                        let at = |a: i32, b: i32| DVec2::new(f64::from(ti * 32 + i + a - n.x), f64::from(tj * 32 + j + b - n.y)) * CELL;
                        let mid = at(0, 0) + CELL * 0.5;
                        if f64::from(built(self.d, self.f.world(mid).as_vec2())) < 7.0 {
                            continue;
                        }
                        let paved = plots.iter().any(|(lo, hi, paved)| *paved && mid.cmpgt(*lo).all() && mid.cmplt(*hi).all());
                        let m = if paved { &mut court } else { &mut land };
                        let ids = [(0, 0), (0, 1), (1, 1), (1, 0)].map(|(a, b)| {
                            let p = self.f.world(at(a, b));
                            m.v(DVec3::new(p.x, self.floor(at(a, b)) - 0.10, p.y), self.up(at(a, b)), DVec2::from(self.st.ground), 0.0)
                        });
                        m.quad(ids);
                    }
                }
                s.once(&land.done(), LAND, DVec3::ZERO, 0.0);
                s.once(&court.done(), mat::SIDEWALK, DVec3::ZERO, 0.0);
            }
        }
    }

    /// One street: roadway with a crown, kerbs and sidewalks, broken where others cross.
    fn street(&self, s: &mut Scene, name: &str, along_u: bool, mid: f64, crossings: &[f64]) -> Vec<(DVec2, DVec2)> {
        let (road, walk) = (self.st.road, self.st.walk);
        let reach = if along_u { self.half.x } else { self.half.y };
        let step = 3.0;
        let n = (2.0 * reach / step) as i32;
        let low = if along_u { 0.0 } else { 0.012 };
        let place = |t: f64, a: f64| if along_u { DVec2::new(t, mid + a) } else { DVec2::new(mid + a, t) };
        let mut ends = Vec::new();
        let mut lines: Vec<(Vec<(f64, f64)>, u32, bool)> = vec![(vec![(-road, 0.02), (-road * 0.5, 0.09), (0.0, 0.12), (road * 0.5, 0.09), (road, 0.02)], self.st.paving, false)];
        if walk > 0.0 {
            lines.push((vec![(road, 0.0), (road + 0.02, 0.15), (road + walk, 0.19), (road + walk + 0.02, -0.4)], mat::SIDEWALK, true));
            lines.push((vec![(-road - walk - 0.02, -0.4), (-road - walk, 0.19), (-road - 0.02, 0.15), (-road, 0.0)], mat::SIDEWALK, true));
        }
        for (rows, material, breaks) in lines {
            // a lane of trodden earth is part of the land
            let mark = |a: f64, t: f64| if material == LAND { DVec2::new(0.0, 0.95 - 0.35 * (a / road).powi(2)) } else { DVec2::new(a, t) };
            let mut m = Mesher::default();
            let mut last: Option<Vec<u32>> = None;
            let mut run = 0;
            for i in 0..=n {
                let t = f64::from(i) * step - reach;
                let p = place(t, 0.0);
                let crossed = breaks && crossings.iter().any(|c| (t - c).abs() < road + 1.0);
                if !self.free(p, 9.0) || !self.open(p) || crossed {
                    last = None;
                    continue;
                }
                let ids: Vec<u32> = rows
                    .iter()
                    .map(|&(a, up)| {
                        let q = self.f.world(place(t, a));
                        m.v(DVec3::new(q.x, self.floor(place(t, a)) + up - low, q.y), self.up(place(t, a)), mark(a, t), if material == LAND { 0.0 } else { 0.4 })
                    })
                    .collect();
                if let Some(l) = &last {
                    for k in 1..ids.len() {
                        // seen from above in both directions of the frame
                        m.quad(if along_u { [l[k - 1], l[k], ids[k], ids[k - 1]] } else { [l[k], l[k - 1], ids[k - 1], ids[k]] });
                    }
                }
                last = Some(ids);
                run += 1;
                if run % 60 == 0 {
                    s.once(&std::mem::take(&mut m).done(), material, DVec3::ZERO, 0.0);
                    last = None;
                    // start the next run on the same line
                    let ids: Vec<u32> = rows
                        .iter()
                        .map(|&(a, up)| {
                            let q = self.f.world(place(t, a));
                            m.v(DVec3::new(q.x, self.floor(place(t, a)) + up - low, q.y), self.up(place(t, a)), mark(a, t), if material == LAND { 0.0 } else { 0.4 })
                        })
                        .collect();
                    last.replace(ids);
                }
            }
            s.once(&m.done(), material, DVec3::ZERO, 0.0);
        }
        // where it leaves the town, and which way it points there
        let ts: Vec<f64> = (0..=n).map(|i| f64::from(i) * step - reach).filter(|&t| self.free(place(t, 0.0), 9.0) && self.open(place(t, 0.0))).collect();
        for run in ts.chunk_by(|a, b| b - a < step * 1.5).filter(|r| r.len() > 3) {
            let line = lots::narrow(&run.iter().map(|&t| self.f.world(place(t, 0.0))).collect::<Vec<_>>());
            self.book.borrow_mut().streets.push(Street { name: name.to_owned(), line, width: (road * 2.0) as f32, limit_kmh: lots::limit(self.d), walk: true });
        }
        if let (Some(&a), Some(&b)) = (ts.first(), ts.last()) {
            for (t, out) in [(a, -1.0), (b, 1.0)] {
                let p = self.f.world(place(t, 0.0));
                ends.push((p, self.f.world(place(t + out, 0.0)) - p));
            }
        }
        ends
    }

    /// Puts a kit with the middle of its front at `front`, looking along `yaw` in the frame.
    fn house(&self, s: &mut Scene, k: &Kit, front: DVec2, yaw: f64, foot: u32, model: String, what: Use) -> bool {
        let (sn, cs) = yaw.sin_cos();
        let (ahead, right) = (DVec2::new(sn, cs), DVec2::new(cs, -sn));
        let corner = |a: f64, b: f64| front + right * (a * k.width * 0.5) - ahead * (b * k.depth);
        let c = [corner(-1.0, 0.0), corner(1.0, 0.0), corner(-1.0, 1.0), corner(1.0, 1.0), corner(0.0, 0.5)];
        if !c.iter().all(|&p| self.free(p, 11.0) && self.open(p)) {
            return false;
        }
        let y = c.map(|p| self.floor(p));
        let (lo, hi) = (y.iter().copied().fold(f64::MAX, f64::min), y.iter().copied().fold(f64::MIN, f64::max));
        let level = hi - 0.12;
        let w = self.f.world(front);
        k.put(s, DVec3::new(w.x, level, w.y), self.f.turn + yaw);
        self.book.borrow_mut().sites.push(Site {
            district: DISTRICTS.iter().position(|d| d.name == self.d.name).unwrap_or_default() as u8,
            what,
            model,
            at: self.f.world(corner(0.0, 0.5)).as_vec2(),
            size: DVec2::new(k.width, k.depth).as_vec2(),
            yaw: Some((self.f.turn + yaw) as f32),
            floors: k.floors,
        });
        if level - lo > 0.05 {
            let m = self.f.world(corner(0.0, 0.5));
            s.put(foot, DVec3::new(m.x, lo - 0.6, m.y), self.f.turn + yaw, DVec3::new(k.width - 0.1, level - lo + 0.62, k.depth - 0.1), 0.0);
        }
        true
    }

    /// Rows of houses round every block. Returns how many.
    fn rows(&self, s: &mut Scene, inner: &[Kit], corners: &[Kit], outer: &[Kit], foot: u32, seed: u32, trees: &mut Vec<(f64, f64, f64)>) -> (usize, Vec<(DVec2, DVec2)>) {
        let st = &self.st;
        let pitch = st.block + 2.0 * (st.road + st.walk);
        let n = (self.half / pitch).ceil().as_ivec2();
        let mut us: Vec<f64> = (-n.x..=n.x + 1).map(|i| (f64::from(i) - 0.5) * pitch.x).collect();
        let mut vs: Vec<f64> = (-n.y..=n.y + 1).map(|i| (f64::from(i) - 0.5) * pitch.y).collect();
        // no two blocks quite the same
        for (k, x) in us.iter_mut().enumerate() {
            *x += (f64::from(unit(seed * 31 + k as u32)) - 0.5) * st.block.x * 0.22;
        }
        for (k, x) in vs.iter_mut().enumerate() {
            *x += (f64::from(unit(seed * 57 + k as u32)) - 0.5) * st.block.y * 0.10;
        }
        let mut ends = Vec::new();
        for (k, &v) in vs.iter().enumerate() {
            ends.extend(self.street(s, &lots::street_name(self.d.quarter, true, k), true, v, &us));
        }
        for (k, &u) in us.iter().enumerate() {
            ends.extend(self.street(s, &lots::street_name(self.d.quarter, false, k), false, u, &vs));
        }
        let side = st.road + st.walk;
        let mut count = 0;
        let mut dice = seed.wrapping_mul(7919);
        let mut roll = move || {
            dice = dice.wrapping_add(1);
            f64::from(unit(dice))
        };
        for v in vs.windows(2) {
            for u in us.windows(2) {
                let (u0, u1, v0, v1) = (u[0] + side, u[1] - side, v[0] + side, v[1] - side);
                let far = !outer.is_empty() && ((v0 + v1) * 0.5).abs() > st.core;
                let (kits, setback, gap) = if far { (outer, 7.5, [3.5, 7.0]) } else { (inner, st.setback, st.gap) };
                if st.trees > 0.0 {
                    let k = ((u1 - u0) / st.trees) as i32;
                    for i in 0..k {
                        for v in [v0 - 0.8, v1 + 0.8] {
                            let p = DVec2::new(u0 + (f64::from(i) + 0.3 + 0.4 * roll()) * st.trees, v);
                            if self.free(p, 12.0) && self.open(p) && roll() < 0.85 {
                                let w = self.f.world(p);
                                trees.push((w.x, w.y, 0.55 + 0.35 * roll()));
                            }
                        }
                    }
                }
                let quarter = std::f64::consts::FRAC_PI_2;
                // each side: start corner, direction, length, facing
                let mut sides = vec![(DVec2::new(u1, v0), DVec2::NEG_X, u1 - u0, 2.0 * quarter), (DVec2::new(u0, v1), DVec2::X, u1 - u0, 0.0)];
                if st.round {
                    let deep = kits.iter().map(|k| k.depth).fold(0.0, f64::max) + 0.3;
                    sides.push((DVec2::new(u1, v1 - deep), DVec2::NEG_Y, v1 - v0 - 2.0 * deep, quarter));
                    sides.push((DVec2::new(u0, v0 + deep), DVec2::Y, v1 - v0 - 2.0 * deep, -quarter));
                }
                for (start, dir, long, facing) in sides {
                    let out = DVec2::new(facing.sin(), facing.cos());
                    let mut t = 0.0;
                    let mut last = usize::MAX;
                    loop {
                        let at_corner = t == 0.0 && !corners.is_empty();
                        let set = if at_corner { corners } else { kits };
                        let mut i = (roll() * set.len() as f64) as usize % set.len();
                        if i == last && !at_corner {
                            i = (i + 1) % set.len();
                        }
                        // the last lot takes whatever still fits
                        let left = long - t;
                        if set[i].width > left {
                            match (0..kits.len()).filter(|&k| kits[k].width <= left).max_by(|&a, &b| kits[a].width.total_cmp(&kits[b].width)) {
                                Some(k) if !at_corner => i = k,
                                _ => break,
                            }
                        }
                        let k = &set[i];
                        let back = if at_corner { 0.0 } else { setback * (0.85 + 0.3 * roll()) };
                        let front = start + dir * (t + k.width * 0.5) - out * back;
                        let yaw = facing + (roll() - 0.5) * 2.0 * st.crooked;
                        let of = if at_corner && set.len() == corners.len() && std::ptr::eq(k, &corners[i]) { Set::Corner } else if far { Set::Outskirts } else { Set::Row };
                        let model = format!("{:?} {:?} {i}", self.d.quarter, of).to_lowercase();
                        let stands = self.house(s, k, front, yaw, foot, model, lots::house_use(self.d.quarter, of, i, k.floors, self.f.world(front)));
                        count += usize::from(stands);
                        if stands && setback > 5.0 {
                            for _ in 0..2 {
                                let p = front - out * (k.depth + 4.0 + 7.0 * roll()) + dir * (roll() - 0.5) * k.width;
                                if self.free(p, 12.0) && self.open(p) && roll() < 0.8 {
                                    let w = self.f.world(p);
                                    trees.push((w.x, w.y, 0.45 + 0.5 * roll()));
                                }
                            }
                        }
                        t += k.width + gap[0] + (gap[1] - gap[0]) * roll();
                        last = i;
                    }
                }
            }
        }
        (count, ends)
    }
}

/// Joins the ends of a few streets to the nearest paved road of the island. Gives the points
/// the new roads run over.
pub fn join(isla: &Isla, book: &RefCell<Draft>, s: &mut Scene, ends: &[(DVec2, DVec2)], most: usize, wide: f64) -> Vec<DVec2> {
    let mut found: Vec<(f64, DVec2, DVec2, DVec3)> = Vec::new();
    for &(p, out) in ends {
        let near = isla
            .map
            .land
            .routes
            .iter()
            .filter(|r| r.spec.half_width_m > 4.0)
            .flat_map(|r| r.stations.iter().step_by(4).filter(|c| !c.bridge).map(move |c| (c, r.spec.half_width_m)))
            .map(|(c, wide)| {
                let q = DVec2::new(f64::from(c.center.x), f64::from(c.center.z));
                let to = (p - q).normalize_or(DVec2::X) * (f64::from(wide) - 1.0);
                (q + to, f64::from(c.center.y))
            })
            .map(|(q, y)| (p.distance(q) * (1.7 - out.dot((q - p).normalize_or_zero())), q, y))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((far, q, y)) = near {
            found.push((far, p, out, DVec3::new(q.x, y, q.y)));
        }
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut used: Vec<(f64, DVec2, DVec2, DVec3)> = Vec::new();
    for f in found {
        if used.len() < most && f.1.distance(f.3.xz()) < 420.0 && used.iter().all(|u| u.1.distance(f.1) > 130.0 && u.3.xz().distance(f.3.xz()) > 60.0) {
            used.push(f);
        }
    }
    let mut under = Vec::new();
    for (_, p, out, q) in used {
        let long = p.distance(q.xz());
        let bend = p + out * long * 0.45;
        let n = (long / 3.0).ceil() as u32;
        let mut m = Mesher::default();
        let mut last: Vec<u32> = Vec::new();
        let on = |t: f64| p * (1.0 - t).powi(2) + bend * 2.0 * t * (1.0 - t) + q.xz() * t * t;
            let mut along = 0.0;
        let first = under.len();
        for i in 0..=n {
            let t = f64::from(i) / f64::from(n);
            let c = on(t);
            let dir = (on((t + 0.01).min(1.0)) - on((t - 0.01).max(0.0))).normalize_or(DVec2::X);
            let side = DVec2::new(-dir.y, dir.x);
            // level across, lifted off the coarse ground, and at the end as high as the road it meets
            let rise = |a: f64| high(isla, c + side * a);
            let own = rise(0.0).max(rise(-wide)).max(rise(wide)) + 0.12;
            let y = own + (q.y + 0.07 - own) * ((t - 0.8) / 0.2).clamp(0.0, 1.0);
            let ids: Vec<u32> = [(-wide - 1.8, -1.5), (-wide, 0.0), (0.0, 0.08), (wide, 0.0), (wide + 1.8, -1.5)]
                .iter()
                .map(|&(a, up)| {
                    let w = c + side * a;
                    m.v(DVec3::new(w.x, y + up, w.y), DVec3::Y, DVec2::new(a, along), 0.3)
                })
                .collect();
            for k in 1..ids.len() {
                if !last.is_empty() {
                    m.quad([last[k - 1], last[k], ids[k], ids[k - 1]]);
                }
            }
            last = ids;
            along += long / f64::from(n);
            under.push(c);
        }
        s.once(&m.done(), mat::ASPHALT, DVec3::ZERO, 0.0);
        let number = book.borrow().streets.iter().filter(|s| s.name.starts_with("Enlace")).count() + 1;
        book.borrow_mut().streets.push(Street { name: format!("Enlace {number}"), line: lots::narrow(&under[first..]), width: (wide * 2.0) as f32, limit_kmh: 50, walk: true });
    }
    under
}

/// Colours of the painted ladies and their neighbours, by the scheme and role in the tint.
fn ladies(stuff: Stuff, tint: f32) -> Skin {
    const BODY: [[f32; 3]; 16] = [
        [0.70, 0.68, 0.62], [0.36, 0.48, 0.30], [0.24, 0.40, 0.62], [0.82, 0.47, 0.55], [0.80, 0.68, 0.34], [0.45, 0.33, 0.58], [0.26, 0.50, 0.52], [0.62, 0.30, 0.24],
        [0.55, 0.60, 0.46], [0.72, 0.56, 0.36], [0.30, 0.36, 0.48], [0.66, 0.62, 0.52], [0.42, 0.20, 0.22], [0.48, 0.58, 0.64], [0.74, 0.66, 0.50], [0.33, 0.42, 0.33],
    ];
    const ACCENT: [[f32; 3]; 16] = [
        [0.10, 0.12, 0.10], [0.08, 0.16, 0.08], [0.04, 0.07, 0.17], [0.30, 0.06, 0.12], [0.30, 0.13, 0.05], [0.14, 0.06, 0.20], [0.04, 0.14, 0.15], [0.08, 0.12, 0.10],
        [0.24, 0.07, 0.06], [0.08, 0.14, 0.10], [0.30, 0.10, 0.06], [0.06, 0.10, 0.20], [0.10, 0.12, 0.08], [0.06, 0.08, 0.14], [0.20, 0.08, 0.06], [0.20, 0.10, 0.04],
    ];
    const SHINGLE: [[f32; 3]; 16] = [
        [0.60, 0.58, 0.52], [0.62, 0.55, 0.30], [0.56, 0.60, 0.70], [0.62, 0.26, 0.36], [0.42, 0.56, 0.38], [0.62, 0.50, 0.70], [0.70, 0.52, 0.30], [0.80, 0.66, 0.40],
        [0.70, 0.62, 0.40], [0.40, 0.30, 0.22], [0.60, 0.50, 0.30], [0.40, 0.46, 0.36], [0.66, 0.56, 0.40], [0.30, 0.38, 0.50], [0.50, 0.30, 0.24], [0.62, 0.56, 0.36],
    ];
    let k = ((tint + 0.1) / 8.0).floor().clamp(0.0, 15.0) as usize;
    let role = (tint + 0.1).floor() as i32 - 8 * k as i32;
    match stuff {
        Stuff::Glass => Skin::Own(mat::GLASS, 0.0),
        Stuff::PaintedWood => {
            let (b, a) = (Vec3::from(BODY[k]), Vec3::from(ACCENT[k]));
            let c = match role {
                0 => b,
                1 => Vec3::new(0.84, 0.80, 0.68),
                2 => a,
                3 => Vec3::from(SHINGLE[k]),
                4 => a * 0.8 + Vec3::new(0.05, 0.03, 0.02),
                5 => b.lerp(Vec3::new(0.55, 0.52, 0.46), 0.5),
                6 => Vec3::splat(0.13),
                _ => b * 0.78,
            };
            Skin::Colour(c.to_array(), Kind::Paint)
        }
        // the boards under the roof felt; from afar the two are one surface
        Stuff::Timber => Skin::Colour([0.12, 0.112, 0.105], Kind::Shingles),
        Stuff::Slate => Skin::Colour([0.11, 0.108, 0.105], Kind::Shingles),
        Stuff::Lead | Stuff::Zinc => Skin::Colour([0.24, 0.25, 0.26], Kind::Metal),
        Stuff::Bronze => Skin::Colour([0.40, 0.27, 0.10], Kind::Metal),
        Stuff::CastIron | Stuff::WroughtIron => Skin::Colour([0.03, 0.03, 0.032], Kind::Metal),
        Stuff::Brick => Skin::Colour([0.30, 0.11, 0.07], Kind::Brick),
        _ => Skin::Colour([0.42, 0.40, 0.37], Kind::Ground),
    }
}

/// Lime stone, zinc roofs, white joinery and grey-green shutters of Paris, London and Berlin.
fn europe(stuff: Stuff, tint: f32) -> Skin {
    match stuff {
        Stuff::PaintedWood => Skin::Colour([0.62, 0.61, 0.57], Kind::Paint),
        Stuff::Stucco | Stuff::Plaster => Skin::Colour([0.58, 0.52, 0.41], Kind::Rear),
        Stuff::Timber => Skin::Colour([0.05, 0.10, 0.08], Kind::Paint),
        Stuff::Zinc | Stuff::Lead => Skin::Colour([0.27, 0.30, 0.33], Kind::Metal),
        Stuff::Slate => Skin::Colour([0.11, 0.12, 0.14], Kind::Shingles),
        Stuff::Terracotta => Skin::Colour([0.42, 0.17, 0.09], Kind::Paint),
        Stuff::Brick => Skin::Colour([0.33, 0.14, 0.09], Kind::Brick),
        Stuff::PaintedSteel => Skin::Colour([0.155, 0.105, 0.070], Kind::Metal),
        s => Skin::Own(city::material(s), tint),
    }
}

/// The brick, slate and white joinery of a London terrace, by the townhouse's own materials.
fn london(material: u32, a: f32, k: u32) -> Skin {
    use crate::house::mat as own;
    match material {
        own::BRICK | own::MORTAR | own::RUBBED => Skin::Colour([[0.30, 0.135, 0.085], [0.40, 0.30, 0.18], [0.24, 0.115, 0.085], [0.34, 0.20, 0.12]][k as usize % 4], Kind::Brick),
        own::SLATE => Skin::Colour([0.10, 0.108, 0.125], Kind::Shingles),
        own::STONE | own::PAVING | own::SETT => Skin::Colour([0.55, 0.51, 0.43], Kind::Paint),
        own::JOINERY => Skin::Colour([0.66, 0.65, 0.60], Kind::Paint),
        own::DOOR => Skin::Colour([[0.02, 0.05, 0.10], [0.16, 0.02, 0.02], [0.02, 0.06, 0.04], [0.02, 0.02, 0.022]][(k as usize + a as usize) % 4], Kind::Paint),
        own::GLASS => Skin::Own(mat::GLASS, 0.0),
        own::IRON => Skin::Colour([0.02, 0.02, 0.022], Kind::Metal),
        own::LEAD => Skin::Colour([0.24, 0.25, 0.27], Kind::Metal),
        own::BRASS => Skin::Colour([0.45, 0.30, 0.11], Kind::Metal),
        own::CLAY => Skin::Colour([0.42, 0.17, 0.09], Kind::Paint),
        own::TIMBER => Skin::Colour([0.24, 0.15, 0.09], Kind::Paint),
        _ => Skin::Colour([0.05, 0.05, 0.05], Kind::Paint),
    }
}

/// The ochre and burnt orange of the fair of 1915.
fn fair(stuff: Stuff, tint: f32) -> Skin {
    match stuff {
        Stuff::Concrete | Stuff::Stucco | Stuff::Plaster => Skin::Colour([0.50, 0.36, 0.22], Kind::Paint),
        Stuff::Travertine | Stuff::Limestone | Stuff::Sandstone | Stuff::Marble => Skin::Colour([0.55, 0.42, 0.28], Kind::Paint),
        Stuff::Terracotta => Skin::Colour([0.45, 0.19, 0.09], Kind::Paint),
        s => europe(s, tint),
    }
}

/// Lime plaster, cedar and green tiles of Morocco; blue and turquoise tiles of the great mosques.
fn south(stuff: Stuff, tint: f32) -> Skin {
    match stuff {
        Stuff::Plaster | Stuff::Stucco => Skin::Colour(
            match (tint + 0.5) as i32 {
                1 => [0.70, 0.60, 0.45],
                2 => [0.62, 0.35, 0.25],
                _ => [0.74, 0.71, 0.65],
            },
            Kind::Paint,
        ),
        Stuff::Adobe | Stuff::Earth => Skin::Colour([0.47, 0.27, 0.17], Kind::Paint),
        Stuff::Brick => Skin::Colour([0.50, 0.33, 0.21], Kind::Brick),
        Stuff::Sandstone => Skin::Colour([0.55, 0.38, 0.26], Kind::Paint),
        Stuff::GlazedTile => Skin::Colour([[0.035, 0.24, 0.30], [0.05, 0.13, 0.36], [0.06, 0.33, 0.36], [0.05, 0.26, 0.13]][(tint.abs() * 3.0) as usize % 4], Kind::Paint),
        Stuff::Terracotta => Skin::Colour([0.07, 0.26, 0.13], Kind::Shingles),
        Stuff::PaintedWood | Stuff::Timber => Skin::Colour([0.24, 0.13, 0.07], Kind::Paint),
        Stuff::Lead => Skin::Colour([0.30, 0.32, 0.34], Kind::Metal),
        Stuff::Cloth => Skin::Colour([0.42, 0.10, 0.06], Kind::Paint),
        s => Skin::Own(city::material(s), tint),
    }
}

/// Lime washes of a Moroccan town: white, cream, ochre and the pink earth of Marrakech.
const WASHES: [[f32; 3]; 9] = [
    [0.66, 0.40, 0.28], [0.70, 0.58, 0.42], [0.60, 0.33, 0.23], [0.72, 0.68, 0.60], [0.64, 0.45, 0.30], [0.68, 0.36, 0.26], [0.58, 0.42, 0.29], [0.73, 0.64, 0.50], [0.56, 0.29, 0.20],
];

/// A whole wooden or brick house of `foreplay-homestead`, as seen from the street.
fn homestead(brief: &HouseBrief) -> Loose {
    let clay = [[0.30, 0.115, 0.075], [0.24, 0.10, 0.075], [0.40, 0.25, 0.15], [0.21, 0.125, 0.09], [0.50, 0.44, 0.34], [0.33, 0.15, 0.09]][(brief.seed / 3) as usize % 6];
    let b = plan::house(brief);
    let (lo, hi, _) = b.extent();
    let m = dress(&b, &DressOptions { structure: false, furniture: false, yard: false, plants: false, grass: 0.0, age: 0.35 });
    Loose::of_house(&m, DVec2::from(lo), DVec2::from(hi), 0.025, LIGHT, clay).floors(b.storeys.len())
}

fn bent(mut m: BuildingModel, name: &str, year: i32) -> BuildingModel {
    m.never_flat(name, year);
    m
}

fn plot(id: &'static str, u: f64, v: f64, turns: f64, clear: f64, finest: f32) -> Plot {
    Plot { id, at: DVec2::new(u, v), turns, clear, finest, paved: true }
}

/// Fills one district. Returns how many houses it got.
pub fn fill(s: &mut Scene, isla: &Isla, book: &RefCell<Draft>, d: &District, trees: &mut Vec<(f64, f64, f64)>, joined: &mut Vec<DVec2>) -> Res<usize> {
    let pi = std::f64::consts::PI;
    let before = s.protos.len();
    let base = Streets {
        turn: 0.0,
        block: DVec2::new(110.0, 58.0),
        road: 5.0,
        walk: 3.2,
        paving: mat::ASPHALT,
        ground: [0.55, 0.12],
        gap: [0.0, 0.0],
        setback: 0.0,
        round: false,
        crooked: 0.0,
        trees: 0.0,
        core: 0.0,
    };
    type SkinOf = fn(Stuff, f32) -> Skin;
    let mut corners: Vec<Job> = Vec::new();
    let mut kits: Vec<Job> = Vec::new();
    let mut outer: Vec<Job> = Vec::new();
    let (st, plots, skin): (Streets, Vec<Plot>, SkinOf) = match d.quarter {
        Quarter::SanFrancisco => {
            for (k, style) in [RowStyle::QueenAnne, RowStyle::Italianate, RowStyle::Stick, RowStyle::QueenAnneTower].into_iter().cycle().take(14).enumerate() {
                let spec = RowHouseSpec { mirror: k % 3 == 1, storeys: if k % 5 == 3 { 3 } else { 2 }, garage: k % 4 == 1, setback: 2.6, ..RowHouseSpec::new(style, 100 + 37 * k as u64) };
                kits.push(Box::new(move || {
                    let m = bent(row_house(&spec)?, &format!("row house {k}"), 1890);
                    Ok(Loose::of_model(&m, 0.02, LIGHT, &|stuff, tint| ladies(stuff, tint % 8.0 + 8.0 * ((k * 5 + 3) % 16) as f32)))
                }));
            }
            for k in 0..4 {
                let style = [RowStyle::Italianate, RowStyle::QueenAnne, RowStyle::Stick, RowStyle::Italianate][k];
                corners.push(Box::new(move || {
                    let m = bent(row_house(&RowHouseSpec { storeys: 3, corner: true, ..RowHouseSpec::over_shop(style, 900 + 11 * k as u64) })?, &format!("corner shop {k}"), 1895);
                    Ok(Loose::of_model(&m, 0.02, LIGHT, &|stuff, tint| ladies(stuff, tint % 8.0 + 8.0 * [9, 4, 13, 6][k] as f32)))
                }));
            }
            let plots = vec![
                plot("sf_city_hall", 60.0, 40.0, 0.0, 24.0, 0.05),
                plot("transamerica_pyramid", 190.0, -230.0, 0.0, 9.0, 0.03),
                Plot { paved: false, ..plot("painted_ladies", -150.0, -150.0, 0.0, 26.0, 0.015) },
                Plot { paved: false, ..plot("palace_of_fine_arts", -90.0, 265.0, 2.0, 12.0, 0.06) },
            ];
            (Streets { turn: 0.07, block: DVec2::new(118.0, 52.0), road: 5.6, walk: 3.6, gap: [0.05, 0.35], trees: 17.0, ..base }, plots, ladies)
        }
        Quarter::OldEurope => {
            for k in 0..11u32 {
                let f = |i: u32| f64::from(unit(k * 13 + i));
                let bays = 3 + (k * 5) % 5;
                let spec = HaussmannSpec {
                    bays,
                    bay: 2.45 + 0.55 * f(1),
                    depth: 13.0,
                    storeys: [3.7 + 0.6 * f(2), 2.5 + 0.4 * f(3), 3.0 + 0.5 * f(4), 2.8 + 0.3 * f(5), 2.7 + 0.3 * f(6), 2.6 + 0.25 * f(7)],
                    door: Some(k % bays),
                    attic_dormers: k % 3 == 0,
                    bare: [true, true],
                    seed: 40 + k,
                    // plastered houses between the stone ones
                    stuff: if k % 4 == 2 { Stuff::Stucco } else { Stuff::Limestone },
                    ..Default::default()
                };
                kits.push(Box::new(move || Ok(Loose::of_model(&bent(haussmann(&spec).map_err(|e| e.to_string())?, &format!("haussmann {k}"), 1865), 0.025, LIGHT, &europe))));
            }
            // the brick townhouses of London, three together as they were built
            for k in 0..4u32 {
                kits.push(Box::new(move || {
                    let mut o = Scene::default();
                    let shared = Shared::new(&mut o);
                    let mut x = 0.0;
                    for i in 0..3 {
                        let own = k * 3 + i;
                        let h = House { x0: x, modules: 18, bays: vec![1.25, 3.145, 5.04], door_bay: [0, 2, 0, 1][k as usize], up: 0.0, tint: (own % 3) as f32, seed: 500 + 97 * u64::from(own) };
                        house::build(&mut o, &shared, &h).map_err(|e| e.to_string())?;
                        x += h.width();
                    }
                    Ok(Loose::of_scene(&o, 0.0, x, 0.03, 2 * LIGHT, &|material, a| london(material, a, k)).floors(4))
                }));
            }
            let plots = vec![
                Plot { paved: false, ..plot("eiffel_tower", -330.0, 190.0, 0.0, 22.0, 0.05) },
                plot("notre_dame", 60.0, 60.0, 0.0, 16.0, 0.09),
                plot("arc_de_triomphe", -280.0, -110.0, 1.0, 34.0, 0.03),
                plot("reichstag", 330.0, -80.0, 1.0, 20.0, 0.06),
                plot("brandenburg_gate", 235.0, 235.0, 0.0, 18.0, 0.03),
                plot("elizabeth_tower", -60.0, -235.0, 0.0, 14.0, 0.03),
                plot("st_pauls", 170.0, -260.0, 0.0, 16.0, 0.07),
            ];
            (Streets { turn: 0.07, block: DVec2::new(86.0, 58.0), road: 5.5, walk: 4.2, ground: [0.1, 0.35], round: true, trees: 11.0, ..base }, plots, europe)
        }
        Quarter::Medina | Quarter::Mosques => {
            for k in 0..9u64 {
                let f = |i: u32| f64::from(unit(k as u32 * 17 + i));
                let spec = RiadSpec { seed: 5 + k, court: 3.8 + 4.6 * f(1), room: 2.4 + 0.8 * f(2), ground_storey: 3.9 + 1.9 * f(3), upper_storey: 2.9 + 1.3 * f(4), door: 2.2, furnished: false, ..Default::default() };
                kits.push(Box::new(move || Ok(Loose::of_model(&bent(fes_riad(&spec).map_err(|e| e.to_string())?, &format!("riad {k}"), 1350), 0.03, LIGHT, &|stuff, tint| match (stuff, south(stuff, tint)) {
                    (Stuff::Plaster | Stuff::Stucco, Skin::Colour(_, kind)) => Skin::Colour(WASHES[k as usize], kind),
                    (_, own) => own,
                }))));
            }
            let lanes = Streets { turn: 0.09, block: DVec2::new(64.0, 36.5), road: 2.3, walk: 0.0, paving: LAND, ground: [0.0, 0.8], gap: [-0.3, 1.0], crooked: 0.05, ..base };
            if d.quarter == Quarter::Medina {
                (lanes, vec![plot("koutoubia", 20.0, 10.0, 0.0, 20.0, 0.03), plot("tighremt", -150.0, -120.0, 0.0, 9.0, 0.02), plot("caravan_camp", 150.0, 150.0, 0.0, 6.0, 0.02)], south)
            } else {
                (lanes, vec![plot("suleymaniye", -120.0, 0.0, 0.0, 16.0, 0.06), plot("shah_mosque", 130.0, 0.0, 0.0, 14.0, 0.06)], south)
            }
        }
        Quarter::MainStreet => {
            for k in 0..8 {
                let brief = HouseBrief { seed: 11 + k, width: [7.4, 8.6, 7.0, 9.1][k as usize % 4], mirror: k % 3 == 0, ..HouseBrief::new(HouseForm::Shop) };
                kits.push(Box::new(move || Ok(homestead(&brief))));
            }
            for k in 0..8 {
                let form = [HouseForm::Victorian, HouseForm::Colonial, HouseForm::Victorian, HouseForm::Victorian][k % 4];
                let brief = HouseBrief { seed: 101 + 7 * k as u64, mirror: k % 2 == 1, garage: 0, ..HouseBrief::new(form) };
                outer.push(Box::new(move || Ok(homestead(&brief))));
            }
            (Streets { turn: 0.06, core: 62.0, block: DVec2::new(92.0, 52.0), road: 6.5, walk: 3.6, ground: [0.6, 0.12], gap: [0.05, 0.3], trees: 14.0, ..base }, vec![plot("federal_hall", 0.0, 0.0, 0.0, 14.0, 0.02), plot("ferris_wheel_1893", 180.0, 110.0, 0.0, 12.0, 0.03)], europe)
        }
        Quarter::Suburb | Quarter::BeachTown | Quarter::Farms => {
            let forms: &[HouseForm] = match d.quarter {
                Quarter::Suburb => &[HouseForm::Colonial, HouseForm::Ranch, HouseForm::Victorian],
                Quarter::BeachTown => &[HouseForm::Ranch, HouseForm::Colonial],
                _ => &[HouseForm::Victorian],
            };
            let kinds = if d.quarter == Quarter::Farms { 4 } else { 10 };
            for k in 0..kinds {
                let brief = HouseBrief { seed: 3 + 7 * k as u64, mirror: k % 2 == 1, ..HouseBrief::new(forms[k % forms.len()]) };
                kits.push(Box::new(move || Ok(homestead(&brief))));
            }
            match d.quarter {
                Quarter::Suburb => (Streets { turn: -0.05, block: DVec2::new(150.0, 66.0), road: 4.6, walk: 2.0, ground: [0.75, 0.0], gap: [5.0, 9.0], setback: 9.0, crooked: 0.05, trees: 15.0, ..base }, vec![], europe),
                Quarter::BeachTown => (Streets { turn: 0.02, block: DVec2::new(120.0, 58.0), road: 4.2, walk: 2.0, ground: [0.3, 0.3], gap: [4.0, 9.0], setback: 6.0, crooked: 0.06, ..base }, vec![Plot { paved: false, ..plot("sutro_baths", -70.0, 170.0, 3.0, 8.0, 0.06) }], europe),
                _ => (Streets { turn: 0.0, block: DVec2::new(300.0, 230.0), road: 2.6, walk: 0.0, paving: LAND, ground: [0.6, 0.1], gap: [150.0, 220.0], setback: 26.0, crooked: 0.4, ..base }, vec![Plot { paved: false, ..plot("log_cabin", -200.0, 120.0, 0.3, 9.0, 0.01) }], europe),
            }
        }
        Quarter::NewYork => return Ok(0),
    };

    let (lo, hi) = d.bounds();
    let f = Frame { middle: d.middle().as_dvec2(), turn: st.turn };
    let mut p = Place { isla, d, f, st, half: ((hi - lo) * 0.5 + Vec2::splat(70.0)).as_dvec2(), taken: Vec::new(), terraces: Vec::new(), book };
    let foot = match d.quarter {
        Quarter::Medina | Quarter::Mosques => foot(s, [0.50, 0.33, 0.22], Kind::Paint),
        Quarter::OldEurope => foot(s, [0.46, 0.42, 0.34], Kind::Paint),
        Quarter::MainStreet | Quarter::Suburb => foot(s, [0.25, 0.13, 0.095], Kind::Brick),
        _ => foot(s, [0.33, 0.31, 0.28], Kind::Paint),
    };
    let mut courts = Vec::new();
    let (kits, corners, outer) = (make(s, &kits)?, make(s, &corners)?, make(s, &outer)?);
    let mut jobs: Vec<Job> = Vec::new();
    for q in &plots {
        let l = landmark(q.id).ok_or(q.id)?;
        let own: SkinOf = match q.id {
            "painted_ladies" => ladies,
            "palace_of_fine_arts" => fair,
            "sf_city_hall" | "transamerica_pyramid" => europe,
            _ => skin,
        };
        let finest = q.finest;
        jobs.push(Box::new(move || Ok(Loose::of_model(&l.build_far()?, finest, 400_000, &own))));
    }
    for (q, k) in plots.iter().zip(make(s, &jobs)?) {
        let yaw = q.turns * pi * 0.5;
        let across = if (q.turns.round() as i32) % 2 == 0 { DVec2::new(k.width, k.depth) } else { DVec2::new(k.depth, k.width) } * 0.5;
        let front = q.at + DVec2::new(yaw.sin(), yaw.cos()) * k.depth * 0.5;
        let level = (0..=8).flat_map(|j| (0..=8).map(move |i| DVec2::new(f64::from(i), f64::from(j)) / 4.0 - 1.0)).map(|c| p.floor(q.at + across * c)).fold(f64::MIN, f64::max);
        p.terraces.push((q.at - across - 1.0, q.at + across + 1.0, level + 0.1, q.clear + 16.0));
        let ok = p.house(s, &k, front, yaw, foot, q.id.to_owned(), lots::landmark_use(q.id));
        println!("  {}: {:.0} by {:.0} m, {} triangles{}", q.id, k.width, k.depth, k.triangles, if ok { "" } else { ", NO ROOM" });
        if ok {
            let r = across + q.clear;
            courts.push((q.at - r, q.at + r, q.paved));
            p.taken.push((q.at - r, q.at + r));
        } else {
            p.terraces.pop();
        }
    }
    p.sheet(s, &courts);
    let (n, ends) = p.rows(s, &kits, &corners, &outer, foot, d.people, trees);
    joined.extend(join(isla, book, s, &ends, 4, p.st.road.clamp(2.6, 4.6)));
    let weight = s.protos[before..].iter().flat_map(|p| &p.lods).map(|l| l.vertices.len()).sum::<usize>() as f64 * 1e-6;
    let t: usize = kits.iter().map(|k| k.triangles).sum();
    println!("{}: {n} houses of {} kinds, {} triangles a kind; {weight:.1} million points in all", d.name, kits.len() + corners.len() + outer.len(), t / kits.len().max(1));
    Ok(n)
}

/// Every district but Midtown. Gives the number of houses and the points that the roads between
/// the districts and the island's own run over.
pub fn all(s: &mut Scene, isla: &Isla, book: &RefCell<Draft>, only: &dyn Fn(&District) -> bool) -> Res<(usize, Vec<DVec2>)> {
    let mut trees = Vec::new();
    let mut joined = Vec::new();
    let mut n = 0;
    for d in DISTRICTS.iter().filter(|d| only(d)) {
        n += fill(s, isla, book, d, &mut trees, &mut joined)?;
    }
    city::trees(s, &trees)?;
    println!("{} street trees", trees.len());
    Ok((n, joined))
}
