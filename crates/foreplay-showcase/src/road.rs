//! The island's roads, asphalt and dirt, as Causeway ribbons on the land.
//!
//! [`strips`] is the one answer to "where is the road's surface": [`mesh`] draws it, the wheels'
//! world and the feet's ground (`play::world`, `play::hero::ground`) ask [`Decks::top`].
use crate::layout::{Layout, MOUTH, RoadKind, mouth_pull, nearest_of, pull};
use crate::mesh::{Mesh, Vertex, mat};
use crate::noise::smoothstep;
use bevy_math::{Vec2, Vec3};
use foreplay_causeway::ribbon::{Dirt, Meets, Point, Ribbon, fine_line};
use std::collections::HashMap;

/// Height of the design line over the layout's road points, whose ground is carved lower.
pub const LIFT: f32 = 0.10;
/// Gravel beside the asphalt (m).
pub const SHOULDER: f32 = 0.8;

/// A road, or the part of one between two paved squares.
#[derive(Debug)]
pub struct Strip {
    /// The design line, a point every metre or so.
    pub line: Vec<Vec3>,
    /// How much wider the asphalt is at each point: a mouth where it opens into another road.
    pub wider: Vec<f32>,
    pub closed: bool,
    pub ribbon: Ribbon,
    pub kind: RoadKind,
}

fn v2(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

fn off_line(p: Vec2, line: &[Vec3], closed: bool) -> f32 {
    let n = line.len();
    let segs = if closed { n } else { n - 1 };
    (0..segs)
        .map(|k| {
            let (a, b) = (v2(line[k]), v2(line[(k + 1) % n]));
            let ab = b - a;
            let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
            p.distance(a + ab * t)
        })
        .fold(f32::MAX, f32::min)
}

/// The asphalt roads and lanes. A lane stops where stone paving begins and at the edge of the
/// coast road, into which it opens.
#[must_use]
pub fn strips(lay: &Layout) -> Vec<Strip> {
    let coast: Vec<_> = lay.roads.iter().filter(|r| r.kind == RoadKind::Asphalt).collect();
    let mut out = Vec::new();
    for (seed, road) in lay.roads.iter().enumerate() {
        let tired = match road.kind {
            RoadKind::Asphalt => 0.55,
            RoadKind::Lane => 0.85,
            _ => continue,
        };
        if road.pts.len() < 2 {
            continue;
        }
        let half = road.width * 0.5;
        let ribbon = Ribbon { half, shoulder: SHOULDER, tired, seed: seed as u32 };
        let pts: Vec<[f32; 3]> = road.pts.iter().map(|p| [p.x, p.y + LIFT, p.z]).collect();
        let mut line: Vec<Vec3> = fine_line(&pts, road.closed, 1.0).into_iter().map(Vec3::from).collect();
        level_with_bridges(lay, &mut line);
        if road.kind == RoadKind::Asphalt {
            out.push(Strip { wider: vec![0.0; line.len()], line, closed: road.closed, ribbon, kind: road.kind });
            continue;
        }
        // metres to the edge of the coast road
        let mouth = |p: Vec3| coast.iter().map(|c| off_line(v2(p), &c.pts, c.closed) - c.width * 0.5).fold(f32::MAX, f32::min);
        let stops = |p: Vec3| mouth(p) < -0.5 || lay.masks(p.x, p.z).paved > 0.5;
        for part in line.split(|p| stops(*p)).filter(|p| p.len() > 3) {
            let mut line = part.to_vec();
            // down onto the paving, over three metres
            for end in [false, true] {
                let n = line.len();
                let at = |i: usize| if end { n - 1 - i } else { i };
                if mouth(line[at(0)]) >= 3.0 {
                    (0..n.min(4)).for_each(|i| line[at(i)].y -= (LIFT + 0.03) * (1.0 - i as f32 / 4.0));
                }
            }
            let wider = line.iter().map(|p| 3.0 * (1.0 - mouth(*p).max(0.0) / 5.5).max(0.0).powi(2)).collect();
            out.push(Strip { line, wider, closed: false, ribbon, kind: road.kind });
        }
    }
    out
}

/// A coast road, into which lanes open.
#[derive(Clone, Debug)]
struct Coast {
    pts: Vec<Vec3>,
    closed: bool,
    half: f32,
}

fn coasts(lay: &Layout) -> Vec<Coast> {
    lay.roads.iter().filter(|r| r.kind == RoadKind::Asphalt).map(|r| Coast { pts: r.pts.clone(), closed: r.closed, half: r.width * 0.5 }).collect()
}

/// [`Meets::onto`] for a lane at `p`: just under the coast road's edge where it opens into it.
fn onto_coast(coast: &[Coast], p: Vec2) -> [f32; 2] {
    coast.iter().map(|c| mouth_pull(&c.pts, c.closed, c.half, p)).max_by(|a, b| a.1.total_cmp(&b.1)).map_or([0.0; 2], |(y, k)| [y + LIFT - 0.03, k])
}

/// A road climbs to the level of its bridge over the last metres before it.
fn level_with_bridges(lay: &Layout, line: &mut [Vec3]) {
    const RAMP: f32 = 16.0;
    for &(c, yaw, span) in &lay.bridges {
        let along = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let half = span * 0.5 + 5.9;
        // metres outside the bridge, for the road that goes over it
        let out = |p: Vec3| {
            let d = (p - c).with_y(0.0);
            let t = d.dot(along);
            ((d - along * t).length() < 5.0 + (t.abs() - half).max(0.0) * 0.4 && (p.y - c.y).abs() < 6.0).then_some(t.abs() - half)
        };
        if !line.iter().any(|p| out(*p).is_some_and(|o| o < 0.0)) {
            continue;
        }
        for p in line.iter_mut() {
            if let Some(o) = out(*p).filter(|o| *o < RAMP) {
                let t = (o / RAMP).max(0.0);
                p.y = c.y + (p.y - c.y) * t * t * (3.0 - 2.0 * t);
            }
        }
    }
}

/// Between the walls of a bridge: where its road ends on the side of `p` can be had from the
/// middle and the half span along the road.
fn on_bridge(lay: &Layout, p: Vec3) -> Option<(Vec3, Vec3)> {
    lay.bridges.iter().find_map(|&(c, yaw, span)| {
        let along = Vec3::new(yaw.sin(), 0.0, yaw.cos());
        let d = (p - c).with_y(0.0);
        let (t, half) = (d.dot(along), span * 0.5 + 5.9);
        (t.abs() < half && (d - along * t).length() < 5.0).then_some((c, along * half))
    })
}

#[derive(Clone, Copy, Debug)]
enum Profile {
    Asphalt(Ribbon),
    /// Lies on the ground as it is.
    Dirt(Dirt),
}

#[derive(Debug)]
struct Piece {
    /// One over the square of its length.
    per: f32,
    a: Vec3,
    b: Vec3,
    /// How much wider the road is at both ends; of dirt, how far it has sunk ([`Trail::sunk`]).
    wider: [f32; 2],
    /// It opens into the coast road here ([`onto_coast`]).
    mouth: bool,
    road: u32,
    /// The open ends of a road are cut square.
    ends: [bool; 2],
    /// A bridge brings its own level surface.
    bridge: bool,
}

/// Every road's surface, quickly found by place.
#[derive(Debug, Default)]
pub struct Decks {
    profiles: Vec<Profile>,
    pieces: Vec<Piece>,
    coast: Vec<Coast>,
    /// The pieces of the coast roads from which a lane's height is drawn there, by [`cell`]: the
    /// road, and the number of its point.
    mouths: HashMap<(i32, i32), Vec<(u32, u32)>>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

const CELL: f32 = 8.0;

/// A dirt road or trail on the ground, a point every metre or less.
#[derive(Debug)]
pub struct Trail {
    pub line: Vec<Vec3>,
    pub closed: bool,
    pub dirt: Dirt,
}

impl Trail {
    /// How far the dirt has sunk into the land at `q` (m): it runs out over its last steps, so that
    /// it goes under the flags of a square and never ends in a sawn edge.
    #[must_use]
    pub fn sunk(&self, q: Vec2) -> f32 {
        if self.closed {
            return 0.0;
        }
        let n = self.line.len();
        // how far in from an end, along the road: all across it the same
        let end = |p: Vec3, inward: Vec3| {
            let (p, inward) = (v2(p), v2(inward));
            if p.distance(q) > 5.0 { f32::MAX } else { (q - p).dot((inward - p).normalize_or_zero()) }
        };
        let k = 2.min(n - 1);
        0.24 * (1.0 - smoothstep(0.2, 2.6, end(self.line[0], self.line[k]).min(end(self.line[n - 1], self.line[n - 1 - k]))))
    }
}

/// Dirt roads (two ruts) and trails (one worn line), without what is paved.
#[must_use]
pub fn trails(lay: &Layout) -> Vec<Trail> {
    // cars need 3 m
    let roads = lay.roads.iter().filter(|r| r.kind == RoadKind::Dirt).map(|r| (&r.pts, r.closed, 0.5 * r.width, if r.width < 3.0 { 0.0 } else { 0.78 }));
    let bikes = lay.trails.iter().map(|t| (t, false, 0.75, 0.0));
    let asphalt: Vec<_> = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt | RoadKind::Lane)).collect();
    let mut out = Vec::new();
    for (seed, (pts, closed, half, track)) in roads.chain(bikes).enumerate() {
        let pts: Vec<[f32; 3]> = pts.iter().map(|p| p.to_array()).collect();
        let line: Vec<Vec3> = fine_line(&pts, closed, 0.7).into_iter().map(Vec3::from).collect();
        let dirt = Dirt { half, track, seed: seed as u32 };
        let stops = |p: &Vec3| {
            let m = lay.masks(p.x, p.z);
            let q = v2(*p);
            // under water, on paving, on asphalt or on something else's way over the ground
            lay.h(p.x, p.z) < 0.25 || m.paved > 0.5 || crate::harbor::on_flags(lay, q) || (m.road > 0.3 && asphalt.iter().any(|r| off_line(q, &r.pts, r.closed) < 0.5 * r.width - 0.4))
        };
        if closed && !line.iter().any(stops) {
            out.push(Trail { line, closed, dirt });
            continue;
        }
        out.extend(line.split(stops).filter(|l| l.len() > 6).map(|l| Trail { line: l.to_vec(), closed: false, dirt }));
    }
    out
}

fn cell(p: Vec2) -> (i32, i32) {
    ((p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32)
}

impl Decks {
    #[must_use]
    pub fn new(lay: &Layout) -> Self {
        let mut o = Self { coast: coasts(lay), ..Self::default() };
        for (r, c) in o.coast.iter().enumerate() {
            let m = Vec2::splat(c.half + MOUTH);
            for k in 0..c.pts.len() - usize::from(!c.closed) {
                let (a, b) = (v2(c.pts[k]), v2(c.pts[(k + 1) % c.pts.len()]));
                let (lo, hi) = (cell(a.min(b) - m), cell(a.max(b) + m));
                for x in lo.0..=hi.0 {
                    for z in lo.1..=hi.1 {
                        o.mouths.entry((x, z)).or_default().push((r as u32, k as u32));
                    }
                }
            }
        }
        for s in strips(lay) {
            let bridges: Vec<bool> = s.line.iter().map(|p| on_bridge(lay, *p).is_some()).collect();
            let from = o.pieces.len();
            o.lay(Profile::Asphalt(s.ribbon), &s.line, s.closed, &s.wider, &bridges, s.ribbon.half + SHOULDER);
            if s.kind == RoadKind::Lane {
                let reach = s.ribbon.half + 3.0 + SHOULDER + 1.5;
                for p in &mut o.pieces[from..] {
                    p.mouth = o.coast.iter().any(|c| off_line(v2(p.a), &c.pts, c.closed) < c.half + MOUTH + reach);
                }
            }
        }
        for t in trails(lay) {
            let sunk: Vec<f32> = t.line.iter().map(|p| t.sunk(v2(*p))).collect();
            o.lay(Profile::Dirt(t.dirt), &t.line, t.closed, &sunk, &vec![false; sunk.len()], t.dirt.reach());
        }
        o
    }

    fn lay(&mut self, profile: Profile, line: &[Vec3], closed: bool, wider: &[f32], bridges: &[bool], reach: f32) {
        self.profiles.push(profile);
        let n = line.len();
        let last = if closed { n } else { n - 1 };
        for k in 0..last {
            let j = (k + 1) % n;
            let (a, b) = (line[k], line[j]);
            let wider = [wider[k], wider[j]];
            let m = Vec2::splat(reach + wider[0].max(wider[1]));
            let (lo, hi) = (cell(v2(a).min(v2(b)) - m), cell(v2(a).max(v2(b)) + m));
            for x in lo.0..=hi.0 {
                for z in lo.1..=hi.1 {
                    self.cells.entry((x, z)).or_default().push(self.pieces.len() as u32);
                }
            }
            let road = self.profiles.len() as u32 - 1;
            let per = 1.0 / (v2(b) - v2(a)).length_squared().max(1e-6);
            self.pieces.push(Piece { a, b, per, wider, mouth: false, road, ends: [!closed && k == 0, !closed && k + 1 == last], bridge: bridges[k] && bridges[j] });
        }
    }

    /// Height of the road surface drawn at `q`, where the land is `ground` high. Only heights that
    /// `counts` accepts; asphalt goes before gravel and dirt, then the higher one wins. `gravel`:
    /// ask for those too.
    #[must_use]
    pub fn top(&self, q: Vec2, ground: f32, gravel: bool, counts: impl Fn(f32) -> bool) -> Option<f32> {
        // of one road only its nearest piece counts: the next one uphill reaches here too, and
        // would make a stair of every slope
        let near = |p: &Piece| {
            let ab = v2(p.b) - v2(p.a);
            let raw = (q - v2(p.a)).dot(ab) * p.per;
            if (p.ends[0] && raw < 0.0) || (p.ends[1] && raw > 1.0) {
                return None;
            }
            let t = raw.clamp(0.0, 1.0);
            let off = q - (v2(p.a) + ab * t);
            Some((off.length_squared(), t, off, ab))
        };
        let (mut asphalt, mut beside): (Option<f32>, Option<f32>) = (None, None);
        let list = self.cells.get(&cell(q))?;
        // the pieces of one road follow each other
        for road in list.chunk_by(|a, b| self.pieces[*a as usize].road == self.pieces[*b as usize].road) {
            let Some((p, (d, t, off, ab))) = road.iter().map(|i| &self.pieces[*i as usize]).filter_map(|p| near(p).map(|n| (p, n))).min_by(|a, b| a.1.0.total_cmp(&b.1.0)) else { continue };
            let (d, side) = (d.sqrt(), off.dot(Vec2::new(-ab.y, ab.x)).signum());
            let r = match self.profiles[p.road as usize] {
                Profile::Asphalt(r) => r,
                Profile::Dirt(dirt) => {
                    if gravel && d <= dirt.reach() {
                        let y = ground + dirt.rise(side * d, q.x, q.y) - (p.wider[0] + (p.wider[1] - p.wider[0]) * t);
                        if counts(y) {
                            beside = Some(beside.map_or(y, |o| o.max(y)));
                        }
                    }
                    continue;
                }
            };
            let lat = side * d / (1.0 + (p.wider[0] + (p.wider[1] - p.wider[0]) * t) / r.half);
            let line = p.a.y + (p.b.y - p.a.y) * t;
            let onto = if p.mouth { self.onto_coast(q) } else { [0.0; 2] };
            let line = line + onto[1] * (onto[0] - line);
            let (y, slot) = if lat.abs() <= r.half {
                (line + if p.bridge { 0.0 } else { r.rise(lat, q.x, q.y) }, &mut asphalt)
            } else if gravel && lat.abs() <= r.half + SHOULDER && !p.bridge {
                (line + r.beside(lat, q.x, q.y, ground - line), &mut beside)
            } else {
                continue;
            };
            if counts(y) {
                *slot = Some(slot.map_or(y, |o| o.max(y)));
            }
        }
        asphalt.or(beside)
    }

    /// As [`onto_coast`], without a look at pieces too far away to draw anything.
    fn onto_coast(&self, q: Vec2) -> [f32; 2] {
        let Some(list) = self.mouths.get(&cell(q)) else { return [0.0; 2] };
        list.chunk_by(|a, b| a.0 == b.0)
            .map(|road| {
                let c = &self.coast[road[0].0 as usize];
                let pieces = road.iter().map(|(_, k)| (c.pts[*k as usize], c.pts[(*k as usize + 1) % c.pts.len()]));
                pull(nearest_of(pieces, q), c.half)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or([0.0; 2], |(y, k)| [y + LIFT - 0.03, k])
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }
}

/// The road without what lies on bridges, which bring their own. Each part, and whether it is a ring.
fn off_bridges(lay: &Layout, strip: &Strip) -> Vec<(Vec<Vec3>, bool)> {
    let on = |p| on_bridge(lay, p);
    let mut line = strip.line.clone();
    if !line.iter().any(|p| on(*p).is_some()) {
        return vec![(line, strip.closed)];
    }
    if strip.closed {
        // a ring starts on a bridge, so that no part goes over its end
        let k = line.iter().position(|p| on(*p).is_some()).unwrap_or(0);
        line.rotate_left(k);
        line.push(line[0]);
    }
    let mut out: Vec<Vec<Vec3>> = vec![Vec::new()];
    let end = |(c, half): (Vec3, Vec3), p: Vec3| if (p - c).dot(half) > 0.0 { c + half } else { c - half };
    let mut before: Option<(Vec3, Vec3)> = None;
    for p in line {
        let now = on(p);
        let part = out.len() - 1;
        match (before, now) {
            (Some(b), None) => out.push(vec![end(b, p), p]),
            (None, Some(b)) => {
                if let Some(last) = out[part].last().copied() {
                    out[part].push(end(b, last));
                }
            }
            (None, None) => out[part].push(p),
            (Some(_), Some(_)) => {}
        }
        before = now;
    }
    out.into_iter().filter(|p| p.len() > 1).map(|p| (p, false)).collect()
}

fn add(m: &mut Mesh, points: &[Point], tris: &[u32], aux: f32) {
    let from = m.vertices.len() as u32;
    m.vertices.extend(points.iter().map(|p| Vertex { pos: p.at, normal: p.normal, uv: p.chart, color: p.look, mat: mat::ASPHALT, aux, wind: 0.0, ao: 1.0 }));
    m.indices.extend(tris.iter().map(|i| i + from));
}

/// All dirt roads and trails; see [`mesh`]. Their aux is below zero.
#[must_use]
pub fn dirt_mesh(lay: &Layout) -> Mesh {
    let mut m = Mesh::new();
    for t in trails(lay) {
        let line: Vec<[f32; 3]> = t.line.iter().map(|p| p.to_array()).collect();
        let (points, tris) = t.dirt.mesh(&line, t.closed, &|x, z| lay.h(x, z) - t.sunk(Vec2::new(x, z)));
        add(&mut m, &points, &tris, -1.0 - t.dirt.seed as f32);
    }
    m
}

/// All asphalt, for the shader's `mat::ASPHALT`: chart in uv, [`Point::look`] in the colour, the
/// road's number in aux.
#[must_use]
pub fn mesh(lay: &Layout) -> Mesh {
    let (all, coasts) = (strips(lay), coasts(lay));
    let mut m = Mesh::new();
    for s in &all {
        let coast = s.kind == RoadKind::Asphalt;
        let wide = |x: f32, z: f32| {
            // the point of the line it was asked for
            let k = (0..s.line.len()).min_by(|a, b| v2(s.line[*a]).distance_squared(Vec2::new(x, z)).total_cmp(&v2(s.line[*b]).distance_squared(Vec2::new(x, z))));
            k.map_or(0.0, |k| s.wider[k])
        };
        let meets = |c: [f32; 2], at: [f32; 2], _: f32| {
            let mut o = Meets { middle: f32::from(u8::from(coast)), edges: if coast { 1.0 } else { 0.75 }, ..Meets::default() };
            if coast {
                // no edge line across the mouth of a lane
                let p = Vec2::from(at);
                if off_line(p, &s.line, s.closed) > 0.5 * s.ribbon.half && all.iter().filter(|l| l.kind == RoadKind::Lane).any(|l| [&l.line[..4], &l.line[l.line.len() - 4..]].iter().any(|e| off_line(p, e, false) < l.ribbon.half + 2.0)) {
                    o.edges = 0.0;
                }
            } else {
                o.wider = wide(c[0], c[1]);
                o.onto = onto_coast(&coasts, Vec2::from(at));
                if o.wider > 0.0 {
                    o.edges = 0.0;
                }
            }
            o
        };
        for (line, closed) in off_bridges(lay, s) {
            let line: Vec<[f32; 3]> = line.iter().map(|p| p.to_array()).collect();
            let (points, tris) = s.ribbon.mesh(&line, closed, &|x, z| lay.h(x, z), &meets);
            add(&mut m, &points, &tris, s.ribbon.seed as f32);
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The short way to a lane's height in a mouth gives what the long one gives.
    #[test]
    fn mouths_are_found_by_place() {
        let lay = Layout::new();
        let decks = Decks::new(&lay);
        let mut drawn = 0;
        for p in decks.pieces.iter().filter(|p| p.mouth) {
            for (x, z) in (0..81).map(|i| ((i % 9) as f32 * 2.3 - 9.2, (i / 9) as f32 * 2.3 - 9.2)) {
                let q = v2(p.a) + Vec2::new(x, z);
                let (long, short) = (onto_coast(&decks.coast, q), decks.onto_coast(q));
                assert_eq!(long[1], short[1], "{q}");
                if long[1] > 0.0 {
                    assert_eq!(long[0], short[0], "{q}");
                    drawn += 1;
                }
            }
        }
        assert!(drawn > 1000, "{drawn}");
    }

    #[test]
    fn wheels_roll_on_what_is_drawn() {
        let lay = Layout::new();
        let (decks, m) = (Decks::new(&lay), mesh(&lay));
        let (mut n, mut hidden, mut off, mut worst) = (0, 0, 0, 0.0f32);
        for t in m.indices.chunks_exact(3).step_by(7) {
            let v = [0, 1, 2].map(|i| &m.vertices[t[i] as usize]);
            if v.iter().any(|v| v.uv[0].abs() > v.color[0] + 0.001) {
                continue;
            }
            let c = v.iter().map(|v| Vec3::from(v.pos)).sum::<Vec3>() / 3.0;
            let Some(top) = decks.top(v2(c), 0.0, false, |y| (y - c.y).abs() < 0.5) else { continue };
            n += 1;
            // where two roads meet the higher one is the road; a bridge deck is level, so its joint has a small lip
            if top > c.y + 0.02 {
                hidden += 1;
                continue;
            }
            // where a mouth fans out its triangles are long
            off += i32::from(c.y - top > 0.02);
            if c.y - top > worst {
                worst = c.y - top;
                println!("{worst} m at {c}");
            }
        }
        println!("{} triangles of road, {n} asked, {hidden} under another road, worst {worst} m", m.triangle_count());
        assert!(n > 10_000 && hidden * 40 < n && off * 1000 < n && worst < 0.06, "{n} {hidden} {off} {worst}");
    }

    #[test]
    fn wheels_sink_into_the_ruts_that_are_drawn() {
        let lay = Layout::new();
        let (decks, m) = (Decks::new(&lay), dirt_mesh(&lay));
        let (mut n, mut off) = (0, 0.0f32);
        for v in m.vertices.iter().step_by(7) {
            let p = Vec3::from(v.pos);
            let land = lay.h(p.x, p.z);
            if p.y <= land + 0.01 {
                continue;
            }
            let Some(top) = decks.top(v2(p), land, true, |y| y > land) else { panic!("no road at {p}") };
            n += 1;
            // where two cross the higher one counts
            off += (top - p.y).abs().min(0.2);
        }
        println!("{} triangles of dirt road, {n} corners, off by {} m", m.triangle_count(), off / n as f32);
        assert!(n > 1500 && off / (n as f32) < 0.012);
    }

    #[test]
    fn no_road_runs_over_the_squares() {
        let lay = Layout::new();
        for s in strips(&lay).iter().filter(|s| s.kind == RoadKind::Lane) {
            assert!(s.line.iter().all(|p| lay.masks(p.x, p.z).paved <= 0.5));
            assert!(s.wider.iter().all(|w| (0.0..=3.6).contains(w)));
        }
        // and dirt goes under before it gets there
        for t in trails(&lay) {
            assert!(t.line.iter().all(|p| !crate::harbor::on_flags(&lay, v2(*p))));
            let ends = [t.line.first(), t.line.last()].into_iter().flatten();
            assert!(t.closed || ends.map(|p| t.sunk(v2(*p))).all(|d| d > 0.2));
        }
    }
}
