// SPDX-License-Identifier: GPL-3.0-only
//! Birds of the island: gulls over the harbour, the lighthouse and the surf beach, terns that fall
//! on fish, pelicans in line round the coast, cormorants on the sea stacks and a frigatebird high
//! over the bay. Fauna grows them, Instinct flies them; only where they live and what they want is
//! chosen here. They sit down and take off by turns, sleep at night, and go up when somebody comes
//! too near or a shot falls.

use super::DynDraw;
use super::world::IslandWorld;
use crate::gpu_skin::{SkinRef, SkinSource};
use crate::layout::Layout;
use crate::mesh::{Mesh, Vertex, mat};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use foreplay_fauna::seabird::Kind;
use foreplay_fauna::seabird_life::{Doing, Life, LifeTemplate, News, Wish};
use foreplay_fauna::{Body, Pose, cormorant, frigatebird, gull, pelican, tern};
use foreplay_gameplay::WorldQuery;
use foreplay_motion::animal::wind::{CALM, Wind};
use std::f32::consts::TAU;
use std::sync::{Arc, OnceLock};

/// Seconds in a step.
pub const STEP: f32 = 1.0 / 60.0;
/// From here on a bird is drawn with fewer feathers, and from there not at all (m).
const FAR: f32 = 15.0;
const GONE: f32 = 700.0;
/// Nearer than this the waves count, not just the level of the sea (m).
const WAVES: f32 = 160.0;
/// Further than this in one step (m) nobody flies: it was put there.
const PUT: f32 = 0.9;
/// How far one of a line flies behind the next (m).
const BEHIND: f32 = 2.7;

const PELICAN: usize = 0;
const GULL: usize = 1;
const TERN: usize = 2;
const FRIGATE: usize = 3;
const CORMORANT: usize = 4;

fn kinds() -> [&'static Kind; 5] {
    [&pelican::CALIFORNIAN, &gull::WESTERN, &tern::ELEGANT, &frigatebird::MAGNIFICENT, &cormorant::DOUBLE_CRESTED]
}

/// The five immutable species recipes are the same in every island scene.
fn template(kind: usize) -> &'static LifeTemplate {
    static FLOCK: [OnceLock<LifeTemplate>; 5] = [const { OnceLock::new() }; 5];
    FLOCK[kind].get_or_init(|| LifeTemplate::new(kinds()[kind]))
}

fn luck(a: f32, b: f32) -> f32 {
    ((a * 127.1 + b * 311.7).sin() * 43_758.547).rem_euclid(1.0)
}

/// A body at rest, for the picture: near or far, wings open or shut.
struct Dress {
    held: Arc<Held>,
    rest: Vec<Vec3>,
}

/// A mesh and the bones that hold each corner of it.
pub struct Held {
    pub mesh: Arc<Mesh>,
    pub bones: Vec<([u32; 4], [f32; 4])>,
}

impl SkinSource for Held {
    fn vertices(&self) -> &[Vertex] {
        &self.mesh.vertices
    }
    fn influences(&self) -> Vec<([u32; 4], [f32; 4])> {
        self.bones.clone()
    }
}

impl Dress {
    fn new(kind: &Kind, body: &Body) -> Self {
        let mut vertices: Vec<Vertex> = body
            .vertices
            .iter()
            .map(|v| Vertex {
                pos: v.pos.to_array(),
                normal: v.normal.to_array(),
                color: [v.colour.x, v.colour.y, v.colour.z, v.rough],
                mat: mat::PLUMAGE,
                // thin ones let the sun through
                aux: if v.hair < 0.0 { 1.0 } else { 0.0 },
                ao: 1.0,
                ..Vertex::default()
            })
            .collect();
        // the plain dark balls get their iris and pupil
        for e in &body.eyes {
            let open = (kind.open / kind.ball).clamp(0.05, 1.0).asin();
            for &i in &body.indices[e.indices.clone()] {
                let v = &mut vertices[i as usize];
                let off = (Vec3::from(v.pos) - e.at).normalize_or(e.gaze).angle_between(e.gaze) / open;
                let c = if off < kind.pupil { Vec3::splat(0.004) } else if off < 1.0 { kind.iris * (1.0 - 0.45 * off * off) } else { Vec3::splat(0.012) };
                v.color = [c.x, c.y, c.z, 0.05];
                v.aux = 2.0;
            }
        }
        let mesh = Arc::new(Mesh { vertices, indices: body.indices.clone() });
        let bones = body.vertices.iter().map(|v| (v.bones.map(u32::from), v.weights)).collect();
        Self { held: Arc::new(Held { mesh, bones }), rest: body.rest.clone() }
    }

    fn draw(&self, joints: &[(Quat, Vec3)], at: Vec3) -> DynDraw {
        bent(&self.held, &self.rest, joints, at)
    }
}

/// `held` bent to `joints`, where every bone is turned to and begins; `rest` is where it began.
pub fn bent(held: &Arc<Held>, rest: &[Vec3], joints: &[(Quat, Vec3)], at: Vec3) -> DynDraw {
    let model = Mat4::from_translation(at);
    let mats: Vec<Mat4> = joints
        .iter()
        .zip(rest)
        .map(|((turn, start), rest)| Mat4::from_rotation_translation(*turn, *start - at - *turn * *rest))
        .collect();
    if crate::gpu_skin::enabled() {
        return DynDraw { mesh: held.mesh.clone(), model, skin: Some(SkinRef { source: held.clone(), mats: Arc::new(mats) }) };
    }
    let mut mesh = (*held.mesh).clone();
    for (v, (bones, weights)) in mesh.vertices.iter_mut().zip(&held.bones) {
        let (p, n) = (Vec3::from(v.pos), Vec3::from(v.normal));
        let (mut q, mut m) = (Vec3::ZERO, Vec3::ZERO);
        for (b, w) in bones.iter().zip(weights).filter(|(_, w)| **w > 0.0) {
            q += mats[*b as usize].transform_point3(p) * *w;
            m += mats[*b as usize].transform_vector3(n) * *w;
        }
        (v.pos, v.normal) = (q.to_array(), m.normalize_or(Vec3::Y).to_array());
    }
    DynDraw { mesh: Arc::new(mesh), model, skin: None }
}

#[derive(Clone, Copy, Debug)]
enum Part {
    /// So many places behind the first of a line.
    Line { line: usize, place: usize },
    /// Circles there, and now and then sits on its own spot.
    Wheel { centre: Vec3, round: f32, spot: Option<Vec3> },
    /// Circles there and falls on fish.
    Fisher { centre: Vec3, round: f32 },
    /// Always up there on the wind.
    Soar { centre: Vec3, round: f32 },
}

#[derive(Clone, Debug)]
struct Bird {
    life: Life,
    kind: usize,
    part: Part,
    own: f32,
    /// When it changes its mind.
    next: f32,
    /// Its bones and the middle of it in the last two steps, and whether its wings are open.
    seen: [Vec<(Quat, Vec3)>; 2],
    at: [Vec3; 2],
    winged: bool,
}

/// A line of pelicans that goes round the coast.
#[derive(Clone, Copy, Debug)]
struct Line {
    /// How far its first one is along [`Birds::coast`], in metres.
    gone: f32,
}

/// All birds of the island.
#[derive(Default)]
pub struct Birds {
    all: Vec<Bird>,
    /// Four a kind: open and shut from near, then from far.
    dress: Vec<[Dress; 4]>,
    /// The way round the island off its shore, closed.
    coast: Vec<Vec2>,
    lines: Vec<Line>,
    /// When the last step was.
    time: f32,
}

impl std::fmt::Debug for Birds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Birds").field("all", &self.all.len()).finish()
    }
}

/// Somebody or something that birds keep away from, and how far (m).
pub type Fright = (Vec3, f32);

impl Birds {
    /// The birds where this island has places for them. Without `bodies` they cannot be drawn.
    #[must_use]
    pub fn new(world: &IslandWorld, bodies: bool) -> Self {
        let coast = coast(world.lay);
        if coast.is_empty() {
            return Self::default();
        }
        let dress = if bodies {
            std::thread::scope(|s| {
                kinds()
                    .map(|k| s.spawn(move || [k.grow(), k.standing(), k.grow_far(), k.standing_far()].map(|b| Dress::new(k, &b))))
                    .into_iter()
                    .map(|h| h.join().expect("a bird"))
                    .collect()
            })
        } else {
            Vec::new()
        };
        let mut birds = Self { all: Vec::new(), dress, coast, lines: Vec::new(), time: 0.0 };
        birds.settle(world);
        birds
    }

    fn settle(&mut self, world: &IslandWorld) {
        let lay = world.lay;
        // ---- pelicans round the coast; the first line begins a little before the harbour
        let round = self.round();
        let bay = lay.harbor.bay_center;
        let near = (0..self.coast.len()).min_by(|a, b| self.coast[*a].distance(xz(bay)).total_cmp(&self.coast[*b].distance(xz(bay)))).unwrap_or(0);
        let there = round * near as f32 / self.coast.len() as f32;
        for (line, (off, many)) in [(-120.0, 7), (0.45 * round, 5)].into_iter().enumerate() {
            let gone = (there + off).rem_euclid(round);
            self.lines.push(Line { gone });
            for place in 0..many {
                let (p, q) = (self.along(gone - BEHIND * place as f32), self.along(gone - BEHIND * place as f32 + 3.0));
                let way = q - p;
                self.add(PELICAN, Part::Line { line, place }, Vec3::new(p.x, 1.2, p.y), way.x.atan2(way.y), false);
            }
        }
        // ---- places to sit: the piers, the sea wall, the wet sand, the sea stacks
        let mut deck = Vec::new();
        for (a, b) in &lay.harbor.piers {
            let along = (*b - *a).with_y(0.0);
            let (long, along) = (along.length(), along.normalize_or(Vec3::Z));
            let side = Vec3::new(along.z, 0.0, -along.x);
            for k in 0..4 {
                let f = k as f32;
                deck.push(*a + along * (long - 1.0 - 3.1 * f - 1.2 * luck(f, long)) + side * (1.1 * (luck(long, f) - 0.5) + if k % 2 == 0 { 0.6 } else { -0.6 }));
            }
        }
        let walk = &lay.harbor.boardwalk;
        deck.extend((0..6).filter_map(|k| walk.get((k * 2 + 1) * walk.len() / 13)).copied());
        let deck = spots(world, deck);
        let beach = lay.surf_beach;
        let sea = Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y);
        let side = Vec3::new(sea.z, 0.0, -sea.x);
        let sand = spots(world, (0..9).map(|k| beach + side * (13.0 * (k as f32 - 4.0) + 6.0 * luck(k as f32, 2.0)) - sea * (5.0 + 5.0 * luck(k as f32, 9.0))).collect());
        let stacks: Vec<Vec<Vec3>> = lay
            .sea_stacks
            .iter()
            .map(|(at, top, wide)| {
                let ring = (0..12).map(|k| Vec3::new(at.x, *top + 6.0, at.z) + turned(TAU * 0.382 * k as f32) * *wide * 0.24 * (k as f32).sqrt());
                // only on top, not on the steps of its side
                let mut on = spots(world, ring.collect());
                let high = on.iter().map(|p| p.y).fold(0.0, f32::max);
                on.retain(|p| p.y > high - 4.0 && p.y > 4.0);
                on
            })
            .collect();
        // ---- gulls and pelicans of the harbour, where there is one
        let harbour = !lay.harbor.piers.is_empty() && lay.h(bay.x, bay.z) < 0.0;
        let mut deck = deck.into_iter();
        for k in 0..if harbour { 11 } else { 0 } {
            let f = k as f32;
            let centre = bay + turned(TAU * luck(f, 1.0)) * 26.0 * luck(f, 3.0) + Vec3::Y * (15.0 + 9.0 * luck(f, 5.0));
            let kind = if k % 5 == 4 { PELICAN } else { GULL };
            self.pair(world, kind, centre, 15.0 + 11.0 * luck(f, 7.0), deck.next());
        }
        // ---- gulls of the lighthouse and of the beach
        let light = if harbour { crate::harbor::lighthouse_at(lay) } else { beach };
        for k in 0..3 {
            let f = k as f32;
            self.pair(world, GULL, light + Vec3::Y * (17.0 + 3.0 * f) + turned(2.0 * f) * 5.0, 20.0 + 4.0 * f, None);
        }
        for (k, spot) in sand.into_iter().enumerate() {
            let f = k as f32;
            self.pair(world, GULL, spot + sea * (12.0 + 14.0 * luck(f, 4.0)) + Vec3::Y * (9.0 + 6.0 * luck(f, 6.0)), 14.0 + 9.0 * luck(f, 8.0), Some(spot));
        }
        // ---- cormorants and gulls on the stacks
        for ((at, top, wide), on) in lay.sea_stacks.iter().zip(stacks) {
            for (k, spot) in on.into_iter().take(6).enumerate() {
                let kind = if k % 3 == 2 { GULL } else { CORMORANT };
                self.pair(world, kind, Vec3::new(at.x, top + 5.0 + k as f32, at.z), wide + 11.0 + 2.0 * k as f32, Some(spot));
            }
        }
        // ---- terns fish off the harbour and off the beach
        for (home, many) in [(xz(bay), 4), (xz(beach) + lay.surf_dir * 75.0, 4)] {
            if lay.h(home.x, home.y) > -1.0 {
                continue;
            }
            for k in 0..many {
                let f = k as f32 + home.x;
                let p = home + xz(turned(TAU * luck(f, 2.0))) * 14.0 * luck(f, 4.0);
                let centre = Vec3::new(p.x, 7.5 + 1.5 * luck(f, 6.0), p.y);
                self.add(TERN, Part::Fisher { centre, round: 11.0 + 7.0 * luck(f, 8.0) }, centre + Vec3::X * 12.0, 0.0, false);
            }
        }
        for (k, home) in [if harbour { bay } else { lay.sea_stacks.first().map_or(beach, |s| s.0) }, light].into_iter().enumerate() {
            let centre = home.with_y(home.y.max(0.0) + 48.0 + 14.0 * k as f32);
            self.add(FRIGATE, Part::Soar { centre, round: 34.0 }, centre + Vec3::X * 34.0, 0.0, false);
        }
    }

    /// One that wheels over a place, or sits on its spot to begin with.
    fn pair(&mut self, world: &IslandWorld, kind: usize, centre: Vec3, round: f32, spot: Option<Vec3>) {
        // clear of what stands there
        let top = (0..16).map(|k| world.lay.ground(centre.x + round * (0.39 * k as f32).cos(), centre.z + round * (0.39 * k as f32).sin())).fold(0.0, f32::max);
        let centre = centre.with_y(centre.y.max(top + 7.0));
        let n = self.all.len() as f32;
        let part = Part::Wheel { centre, round, spot };
        match spot {
            Some(p) if luck(n, 11.0) < 0.7 => {
                self.add(kind, part, p, TAU * luck(n, 13.0), true);
            }
            _ => self.add(kind, part, centre + turned(TAU * luck(n, 15.0)) * round, 0.0, false),
        }
    }

    fn add(&mut self, kind: usize, part: Part, at: Vec3, yaw: f32, seated: bool) {
        let n = self.all.len() as f32;
        let own = luck(n + 1.0, kind as f32 + 1.0);
        let rig = template(kind);
        let mut life = if seated { rig.sitting(at, yaw, own) } else { rig.flying(at, yaw, own) };
        if !seated && let Part::Wheel { centre, round, .. } | Part::Fisher { centre, round } | Part::Soar { centre, round } = part {
            life.wish = Wish::Circle { centre, round };
        }
        self.all.push(Bird { life, kind, part, own, next: 8.0 + 50.0 * luck(own, 21.0), seen: Default::default(), at: [at; 2], winged: true });
    }

    fn round(&self) -> f32 {
        (0..self.coast.len()).map(|k| self.coast[k].distance(self.coast[(k + 1) % self.coast.len()])).sum()
    }

    /// The place so many metres along the coast. Its points lie equally far apart.
    fn along(&self, gone: f32) -> Vec2 {
        let n = self.coast.len();
        let f = (gone / self.round()).rem_euclid(1.0) * n as f32;
        let k = f as usize;
        self.coast[k % n].lerp(self.coast[(k + 1) % n], f.fract())
    }

    /// On by [`STEP`]. `t` is the time of the game, `dark` 0 by day and 1 at night. What they do to
    /// the water comes back: where, and how fast.
    pub fn step(&mut self, world: &IslandWorld, eye: Vec3, wind: Vec2, dark: f32, frights: &[Fright], t: f32) -> Vec<(Vec3, f32)> {
        self.time = t;
        if self.all.is_empty() {
            return Vec::new();
        }
        // the first of a line sets how far the line is
        let round = self.round();
        for (k, line) in self.lines.iter_mut().enumerate() {
            let first = self.all.iter().find(|b| matches!(b.part, Part::Line { line, place: 0 } if line == k));
            line.gone = (line.gone + first.map_or(10.0, |b| b.life.way.with_y(0.0).length()) * STEP).rem_euclid(round);
        }
        let goals: Vec<Option<Vec2>> = self
            .all
            .iter()
            .map(|b| match b.part {
                Part::Line { line, place } => Some(self.along(self.lines[line].gone - BEHIND * place as f32 + 26.0)),
                _ => None,
            })
            .collect();
        // eight at a time are worth handing over
        let step = |b: &mut Bird, goal: Option<Vec2>| {
            let mut splashes = Vec::new();
            b.want(world, goal, dark, frights, t);
            let p = b.life.at();
            let air = super::weather::wind_at(wind, p, t, super::weather::canopy(world.lay, p));
            b.life.fly.wind = Wind { blows: Vec3::new(air.x, 0.0, air.y).clamp_length_max(9.0), time: t, ..CALM };
            let near = b.life.at().distance(eye) < WAVES;
            let sits = b.life.doing == Doing::Sitting || matches!(b.life.wish, Wish::Sit { .. });
            // one that stands on a pier need not know the waves under it
            let wet = near && (b.life.doing != Doing::Sitting || b.life.sit.float > 0.0);
            let ground = |p: Vec3| if sits { world.ground_below(p + Vec3::Y * 0.6) } else { world.lay.ground(p.x, p.z) };
            let sea = |p: Vec3| {
                let bed = world.lay.h(p.x, p.z);
                if bed > -0.05 {
                    bed - 1.0
                } else if wet && p.y < 5.0 {
                    world.water(p.x, p.z, t).map_or(bed - 1.0, |w| w.height)
                } else {
                    0.0
                }
            };
            b.life.step(STEP, ground, sea);
            for n in b.life.news() {
                if let News::Splash { at, speed } = n
                    && near
                {
                    splashes.push((at, speed));
                }
            }
            b.keep();
            splashes
        };
        let mut packs: Vec<(&mut [Bird], &[Option<Vec2>])> = self.all.chunks_mut(8).zip(goals.chunks(8)).collect();
        crate::workers::each_mut(&mut packs, |_, (birds, goals)| birds.iter_mut().zip(goals.iter()).flat_map(|(b, g)| step(b, *g)).collect::<Vec<_>>()).concat()
    }

    /// All that are in view from `eye`, at the time `t` of the game.
    #[must_use]
    pub fn draws(&self, eye: Vec3, t: f32) -> Vec<DynDraw> {
        if self.dress.is_empty() {
            return Vec::new();
        }
        let part = ((t - self.time) / STEP).clamp(0.0, 1.0);
        let out = |b: &Bird| {
            let at = b.at[0].lerp(b.at[1], part);
            let far = at.distance(eye);
            let [was, now] = &b.seen;
            if far > GONE || now.is_empty() {
                return None;
            }
            let joints: Vec<(Quat, Vec3)> = was.iter().zip(now).map(|(a, b)| (a.0.lerp(b.0, part), a.1.lerp(b.1, part))).collect();
            Some(self.dress[b.kind][usize::from(!b.winged) + if far > FAR { 2 } else { 0 }].draw(&joints, at))
        };
        crate::workers::each(&self.all, out).into_iter().flatten().collect()
    }

    /// Where bird `n` is and which way it looks, for a picture of it.
    #[must_use]
    pub fn whereabouts(&self, n: usize) -> Option<(Vec3, Vec3)> {
        let l = &self.all.get(n)?.life;
        let yaw = if l.winged() { l.way.x.atan2(l.way.z) } else { l.sit.yaw };
        Some((l.at(), turned(yaw)))
    }
}

impl Bird {
    /// Makes up its mind.
    fn want(&mut self, world: &IslandWorld, goal: Option<Vec2>, dark: f32, frights: &[Fright], t: f32) {
        let at = self.life.at();
        match self.part {
            Part::Line { .. } => {
                if let Some(to) = goal {
                    self.life.wish = Wish::Skim { to: Vec3::new(to.x, 0.0, to.y) };
                }
            }
            Part::Soar { centre, round } => self.life.wish = Wish::Circle { centre, round },
            Part::Fisher { centre, round } => {
                if self.life.doing == Doing::Flying && !matches!(self.life.wish, Wish::Fish { .. }) {
                    self.life.wish = Wish::Circle { centre, round };
                    if t > self.next && at.y > 5.0 && dark < 0.6 {
                        self.next = t + 6.0 + 11.0 * luck(t, self.own);
                        let fish = at + self.life.way.with_y(0.0) * 1.3;
                        // where it is deep enough to fall into
                        if (0..8).map(|k| fish + turned(TAU * 0.125 * k as f32) * 5.0).all(|p| world.lay.h(p.x, p.z) < -1.0) {
                            self.life.wish = Wish::Fish { at: fish.with_y(-0.6) };
                        }
                    }
                }
            }
            Part::Wheel { centre, round, spot } => {
                let circle = Wish::Circle { centre, round };
                let Some(spot) = spot else {
                    self.life.wish = circle;
                    return;
                };
                // one bolder than the other
                let bold = 0.7 + 0.6 * self.own;
                let danger = |p: Vec3| frights.iter().any(|(f, r)| f.distance(p) < r * bold);
                let sits = self.life.doing == Doing::Sitting;
                self.life.sit.mark = frights.iter().map(|f| f.0).filter(|f| f.distance(at) < 12.0).min_by(|a, b| a.distance(at).total_cmp(&b.distance(at)));
                if sits && danger(at) {
                    self.life.wish = circle;
                    self.next = t + 14.0 + 22.0 * luck(t, self.own);
                } else if t > self.next {
                    let r = luck(t, self.own + 0.5);
                    match self.life.wish {
                        Wish::Sit { .. } if sits && dark < 0.6 && r < 0.22 => {
                            self.life.wish = circle;
                            self.next = t + 25.0 + 45.0 * luck(r, 1.0);
                        }
                        // a few steps, and a look at what lies there
                        Wish::Sit { .. } if sits && dark < 0.6 => {
                            let off = turned(TAU * luck(r, 2.0)) * luck(r, 3.0).sqrt();
                            // never over an edge
                            let to = spot + off * 1.4;
                            let level = |p: Vec3| (world.ground_below(p + Vec3::Y * 0.6) - at.y).abs() < 0.22;
                            let ahead = (to - at).normalize_or_zero() * 0.35;
                            if (0..=8).all(|k| level(at.lerp(to, k as f32 / 8.0))) && level(to + ahead) && !world.blocked(to + Vec3::Y * 0.1, 0.2) {
                                self.life.wish = Wish::Sit { at: to };
                            }
                            if r > 0.7 && self.kind == GULL {
                                self.life.sit.pick(1 + (3.0 * luck(r, 4.0)) as u32);
                            }
                            self.next = t + 5.0 + 9.0 * luck(r, 5.0);
                        }
                        Wish::Circle { .. } if !danger(spot) => {
                            self.life.wish = Wish::Sit { at: spot };
                            self.next = t + 30.0 + 40.0 * luck(r, 6.0);
                        }
                        _ => self.next = t + 6.0,
                    }
                } else if matches!(self.life.wish, Wish::Sit { .. }) && !sits && danger(spot) {
                    self.life.wish = circle;
                    self.next = t + 12.0;
                }
            }
        }
    }

    /// Keeps the step it has just made, to be drawn.
    fn keep(&mut self) {
        let (at, winged) = (self.life.at(), self.life.winged());
        let Pose { joints, .. } = self.life.pose();
        self.seen.swap(0, 1);
        self.seen[1] = joints;
        self.at = [self.at[1], at];
        if self.winged != winged || self.seen[0].len() != self.seen[1].len() || self.at[0].distance(at) > PUT {
            self.seen[0] = self.seen[1].clone();
            self.at[0] = at;
        }
        self.winged = winged;
    }
}

fn xz(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

fn turned(yaw: f32) -> Vec3 {
    Vec3::new(yaw.sin(), 0.0, yaw.cos())
}

/// Those of the places where a bird can stand, on what is below them, and apart from each other.
fn spots(world: &IslandWorld, places: Vec<Vec3>) -> Vec<Vec3> {
    let mut on: Vec<Vec3> = Vec::new();
    for p in places {
        let g = p.with_y(world.ground_below(p + Vec3::Y * 0.6));
        let level = (0..4).all(|k| (world.ground_below(g + turned(TAU * 0.25 * k as f32) * 0.18 + Vec3::Y * 0.6) - g.y).abs() < 0.25);
        if level && g.y > 0.35 && !world.blocked(g + Vec3::Y * 0.1, 0.2) && on.iter().all(|o| o.distance(g) > 0.8) {
            on.push(g);
        }
    }
    on
}

/// The way round the island, some 40 m off its shore and off the sea stacks, equal steps apart.
fn coast(lay: &Layout) -> Vec<Vec2> {
    const N: usize = 180;
    let way = |k: usize| Vec2::from_angle(TAU * k as f32 / N as f32);
    let mut far: Vec<f32> = (0..N)
        .map(|k| {
            let shore = (1..160).rev().map(|r| 10.0 * r as f32).find(|r| lay.h(way(k).x * r, way(k).y * r) > -0.8).unwrap_or(0.0);
            shore + 40.0
        })
        .collect();
    if far.iter().any(|r| *r <= 40.0 || *r > 1500.0) {
        return Vec::new();
    }
    for (at, _, wide) in &lay.sea_stacks {
        for (k, r) in far.iter_mut().enumerate() {
            let along = xz(*at).dot(way(k));
            if along > 0.0 && xz(*at).distance(way(k) * along) < wide + 14.0 {
                *r = r.max(along + wide + 14.0);
            }
        }
    }
    // the outermost near by, then rounded off
    let wide: Vec<f32> = (0..N).map(|k| (0..13).map(|d| far[(k + N + d - 6) % N]).fold(0.0, f32::max)).collect();
    let soft = |k: usize| (0..13).map(|d| wide[(k + N + d - 6) % N]).sum::<f32>() / 13.0;
    let ring: Vec<Vec2> = (0..N).map(|k| way(k) * soft(k)).collect();
    // equal steps
    let step = |k: usize| ring[k].distance(ring[(k + 1) % N]);
    let whole: f32 = (0..N).map(step).sum();
    let (mut k, mut left) = (0, 0.0);
    (0..2 * N)
        .map(|i| {
            let want = whole * i as f32 / (2 * N) as f32;
            while k + 1 < N && left + step(k) < want {
                left += step(k);
                k += 1;
            }
            ring[k].lerp(ring[(k + 1) % N], ((want - left) / step(k).max(1e-3)).min(1.0))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newly_seated_birds_keep_their_spot_and_fliers_keep_their_circle() {
        let mut flock = Birds::default();
        let (at, centre) = (Vec3::X, Vec3::Y * 12.0);
        let part = Part::Wheel { centre, round: 16.0, spot: Some(at) };
        flock.add(GULL, part, at, 0.2, true);
        flock.add(GULL, part, centre, 0.7, false);
        let (sit, fly) = (&flock.all[0], &flock.all[1]);
        assert_eq!(sit.life.wish, Wish::Sit { at });
        assert_eq!(sit.life.doing, Doing::Sitting);
        assert_eq!(sit.life.way, Vec3::ZERO);
        assert_eq!(sit.life.pose().joints, Life::sitting(kinds()[GULL], at, 0.2, sit.own).pose().joints);
        assert_eq!(fly.life.wish, Wish::Circle { centre, round: 16.0 });
        assert_eq!(fly.life.doing, Doing::Flying);
        assert_eq!(fly.life.pose().joints, Life::new(kinds()[GULL], centre, 0.7, fly.own).pose().joints);
    }

    fn island() -> &'static Layout {
        static LAY: std::sync::OnceLock<Layout> = std::sync::OnceLock::new();
        LAY.get_or_init(Layout::new)
    }

    /// Three minutes at the harbour: nobody jumps or flies through the land, the lines stay out
    /// over the sea, terns get wet, some sit and some fly.
    #[test]
    fn they_live_round_the_island() {
        let world = IslandWorld::new(island());
        let mut b = Birds::new(&world, false);
        let count = |k: usize| b.all.iter().filter(|b| b.kind == k).count();
        println!("{:?} birds, {:.0} m of coast", [0, 1, 2, 3, 4].map(count), b.round());
        for (n, x) in b.all.iter().enumerate() {
            println!("{n} {} {:?} {:.1}", x.life.kind.name, x.part, x.life.at());
        }
        assert!((0..5).all(|k| count(k) > 1), "every kind has a place");
        let eye = world.lay.harbor.plaza;
        let (mut last, mut wet, mut landed, mut worst) = (b.all.iter().map(|b| b.life.at()).collect::<Vec<_>>(), 0, 0, 0.0f32);
        let mut sat: Vec<bool> = b.all.iter().map(|b| b.life.doing == Doing::Sitting).collect();
        let began = std::time::Instant::now();
        for k in 0..60 * 180 {
            wet += b.step(&world, eye, Vec2::new(3.0, 2.0), 0.0, &[], k as f32 * STEP).len();
            for ((n, x), (l, s)) in b.all.iter().enumerate().zip(last.iter_mut().zip(&mut sat)) {
                let p = x.life.at();
                assert!(p.is_finite());
                worst = worst.max(p.distance(*l));
                assert!(p.distance(*l) < 0.6, "{n} {} {:?} jumps from {l} to {p}", x.life.kind.name, x.life.doing);
                *l = p;
                let sits = x.life.doing == Doing::Sitting;
                landed += usize::from(sits && !*s);
                *s = sits;
                if matches!(x.part, Part::Line { .. }) {
                    assert!(world.lay.h(p.x, p.z) < 0.0, "{n} left the sea at {p}");
                }
                if x.life.doing == Doing::Flying {
                    assert!(p.y > world.lay.h(p.x, p.z), "{n} {} is in the ground at {p}", x.life.kind.name);
                }
            }
        }
        println!("{wet} splashes, {landed} landings, worst step {worst:.2} m, {:.0} us a step", began.elapsed().as_micros() as f32 / 10800.0);
        assert!(wet > 5 && landed > 10);
        let sitting = sat.iter().filter(|s| **s).count();
        assert!(sitting > 5 && sitting < b.all.len() - 5, "{sitting} of {} sit", b.all.len());
    }

    /// Trail Island has other places, and birds as well: a minute of them.
    #[test]
    fn they_live_on_trail_island() {
        let lay = crate::launch::level_layout("trail-island");
        let world = IslandWorld::apart(&lay);
        let mut b = Birds::new(&world, false);
        println!("{} birds, {:.0} m of coast", b.all.len(), b.round());
        assert!(b.all.len() > 12);
        let mut last: Vec<Vec3> = b.all.iter().map(|b| b.life.at()).collect();
        for k in 0..3600 {
            b.step(&world, lay.surf_beach, Vec2::new(3.0, 2.0), 0.0, &[], k as f32 * STEP);
            for (n, (x, l)) in b.all.iter().zip(&mut last).enumerate() {
                let p = x.life.at();
                assert!(p.is_finite() && p.distance(*l) < 0.6, "{n} {} {:?} jumps from {l} to {p}", x.life.kind.name, x.life.doing);
                *l = p;
            }
        }
    }

    /// Whoever sits goes up when somebody walks up to it or fires near by.
    #[test]
    fn they_go_up_when_frightened() {
        let world = IslandWorld::new(island());
        let mut b = Birds::new(&world, false);
        let calm = |b: &Birds| b.all.iter().filter(|b| b.life.doing == Doing::Sitting).count();
        let bay = world.lay.harbor.bay_center;
        let near = |b: &Birds| b.all.iter().filter(|b| b.life.doing == Doing::Sitting && b.life.at().distance(bay) < 200.0).count();
        assert!(near(&b) > 2, "{} of {} sit by the harbour", near(&b), calm(&b));
        for k in 0..240 {
            let shot = [(bay, 300.0)];
            b.step(&world, bay, Vec2::ZERO, 0.0, if k < 120 { &shot } else { &[] }, k as f32 * STEP);
        }
        assert_eq!(near(&b), 0, "they still sit");
    }
}
