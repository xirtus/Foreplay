// SPDX-License-Identifier: MPL-2.0

//! Where one of the animals was bitten: `foreplay_fauna::wound` makes the skin, the fat
//! and the flesh there and tears them, and this keeps such places going beside the
//! game and turns them into triangles.
//!
//! A bite takes longer than a picture of the game has, so it is worked out on a
//! thread of its own and shown when it is ready. A film waits for it.

use super::road::ground_height;
use super::wildlife::{COAT, Pelt};
use super::{Mesh, Vertex};
use bevy_math::{IVec3, Quat, Vec2, Vec3};
use foreplay_eris::living::life::Species;
use foreplay_fauna::wound::{Corner, Detail, Layer, Tissue, Wound};
use foreplay_fauna::{Part, Plan, Pose};
use std::collections::{HashMap, HashSet};
use std::thread::JoinHandle;

/// Skin, fat, flesh and blood that already are where they belong in the world.
pub(super) const SORE: u32 = 79;
/// So many drops lie about at most.
const DROPS: usize = 1500;

/// A jaw at a place: where, and how that head is turned.
pub(super) type Teeth = (Vec3, Quat);

/// What the teeth do there now.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) enum Does {
    #[default]
    Nothing,
    /// The fangs are in, as at the throat: holes that bleed.
    Holds,
    /// It has a piece between its teeth and pulls.
    Tears,
}

/// A piece of the skin of the whole animal, for the patch that takes its place.
struct Hide {
    /// Which vertices of the whole animal the patch covers.
    gone: Vec<u32>,
    /// Those by where they are at rest, in squares of two centimetres.
    near: HashMap<IVec3, Vec<u32>>,
    /// Their places at rest, how rough, how long the hair and which way it lies.
    look: Vec<(Vec3, Vec2, Vec3)>,
    /// Locks of hair that grow there: where on the patch, and their seven corners
    /// against the skin under them, with their looks.
    locks: Vec<(Vec2, [Vertex; 7])>,
}

/// One place, with all that a thread needs to go on with it.
struct Place {
    wound: Wound,
    hide: Hide,
    ground: Under,
    does: Does,
    /// Grams that were bitten off here, and whether some of it just now.
    had: f32,
    gave: bool,
}

/// The ground round a place: asking the land itself for every corner takes far too long.
#[derive(Default)]
struct Under {
    from: Vec2,
    high: Vec<f32>,
}

impl Under {
    const SIDE: usize = 33;
    const STEP: f32 = 0.10;

    fn near(&mut self, at: Vec3) {
        let half = 0.5 * Self::STEP * (Self::SIDE - 1) as f32;
        let middle = Vec2::new(at.x, at.z);
        if !self.high.is_empty() && middle.distance(self.from + half) < 0.6 {
            return;
        }
        self.from = middle - half;
        let of = |i: usize| self.from + Vec2::new((i % Self::SIDE) as f32, (i / Self::SIDE) as f32) * Self::STEP;
        self.high = (0..Self::SIDE * Self::SIDE).map(|i| ground_height(of(i).x, of(i).y)).collect();
    }

    fn at(&self, p: Vec3) -> f32 {
        let last = (Self::SIDE - 1) as f32;
        let q = ((Vec2::new(p.x, p.z) - self.from) / Self::STEP).clamp(Vec2::ZERO, Vec2::splat(last - 0.001));
        let (i, f) = (q.floor().as_uvec2(), q.fract());
        let h = |x: u32, y: u32| self.high[(i.y + y) as usize * Self::SIDE + (i.x + x) as usize];
        let [a, b] = [0, 1].map(|y| h(0, y) + (h(1, y) - h(0, y)) * f.x);
        a + (b - a) * f.y
    }
}

struct Sore {
    /// Which of the herd, and who that was.
    prey: usize,
    id: u32,
    part: Part,
    /// None while a thread has it.
    place: Option<Box<Place>>,
    busy: Option<JoinHandle<(Box<Place>, Mesh)>>,
    mesh: Mesh,
    /// Seconds that have not been worked out yet.
    late: f32,
    gave: bool,
    shown: bool,
    /// Whether teeth were ever in it: until then the whole animal's own skin is drawn.
    bitten: bool,
    /// Seconds nobody has touched it, and where the body lay then.
    idle: f32,
    lay: Vec3,
}

#[derive(Default)]
pub(super) struct Sores {
    all: Vec<Sore>,
    /// Finely made, and waited for: for a film of whom that kind catches.
    pub(super) film: Option<Species>,
    /// Whose skin has other holes in it than the last time somebody asked.
    news: HashSet<usize>,
}

impl Sore {
    /// Whether nothing happens there any more: nobody bites, what hung has come to rest,
    /// and the body lies still.
    fn rests(&mut self, does: Does, pose: &Pose) -> bool {
        let lies = pose.joints.first().map_or(Vec3::ZERO, |j| j.1);
        if does != Does::Nothing || lies.distance(self.lay) > 0.002 {
            (self.idle, self.lay) = (0.0, lies);
        }
        self.idle += self.late;
        let rests = self.idle > 12.0;
        if rests {
            self.late = 0.0;
        }
        rests
    }
}

impl Sores {
    fn find(&self, prey: usize, part: Part) -> Option<usize> {
        let mut all = self.all.iter();
        all.position(|s| s.prey == prey && s.part == part)
    }

    /// Gets a place ready to be bitten, if it is not there yet: the skin nearest to
    /// `teeth` on an animal that lies as in `pose`. `jaw` is how wide the mouth is.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ready(&mut self, (prey, id): (usize, u32), part: Part, plan: &Plan, pose: Pose, pelt: &Pelt, teeth: Vec3, jaw: f32) {
        if self.find(prey, part).is_some() {
            return;
        }
        // Four holes need no fine flesh.
        let detail = if self.film.is_some() && part == Part::Belly { Detail::FILM } else { Detail::GAME };
        let (plan, skin) = (plan.clone(), Skin::of(pelt));
        let busy = std::thread::spawn(move || {
            let (under, body) = (plan.under(), plan.grow(0.012));
            // Round a neck there is less room.
            let wide = if part == Part::Belly { 4.0 } else { 2.6 };
            let wound = Wound::at(&plan, &under, &body, &pose, teeth, jaw, wide * jaw, detail);
            let hide = skin.under(&wound);
            let place = Place { wound, hide, ground: Under::default(), does: Does::Nothing, had: 0.0, gave: false };
            let mesh = place.mesh();
            (Box::new(place), mesh)
        });
        self.all.push(Sore { prey, id, part, place: None, busy: Some(busy), mesh: Mesh::default(), late: 0.0, gave: false, shown: false, bitten: false, idle: 0.0, lay: Vec3::ZERO });
    }

    /// Whether what the teeth had there came off since the last question.
    pub(super) fn gave(&mut self, prey: usize, part: Part) -> bool {
        let i = self.find(prey, part);
        i.is_some_and(|i| std::mem::take(&mut self.all[i].gave))
    }

    /// Time goes by. `pose` tells how the animal lies now, none if it is another one by
    /// now, and whether anybody could see it; `teeth` what somebody's teeth do at that place, and where they are.
    pub(super) fn step(&mut self, dt: f32, pose: impl Fn(usize, u32) -> Option<(Pose, bool)>, teeth: impl Fn(usize, Part) -> (Does, Teeth)) {
        let film = self.film.is_some();
        let news = &mut self.news;
        self.all.retain_mut(|s| {
            s.late += dt;
            let Some((pose, seen)) = pose(s.prey, s.id) else {
                news.insert(s.prey);
                // A thread that is still at it finishes for nobody.
                return false;
            };
            if !seen {
                s.late = 0.0;
                return true;
            }
            for turn in 0..if film { 2 } else { 1 } {
                if s.busy.as_ref().is_some_and(|b| film || b.is_finished())
                    && let Some(Ok((mut place, mesh))) = s.busy.take().map(JoinHandle::join)
                {
                    s.gave |= std::mem::take(&mut place.gave);
                    if s.bitten && !s.shown {
                        news.insert(s.prey);
                    }
                    (s.mesh, s.shown, s.place) = (mesh, s.bitten, Some(place));
                }
                let (does, at) = teeth(s.prey, s.part);
                s.bitten |= does != Does::Nothing;
                if s.late > 0.0
                    && turn == 0
                    && s.bitten
                    && !s.rests(does, &pose)
                    && let Some(mut place) = s.place.take()
                {
                    // What took too long is left out, or it would never catch up.
                    let (time, pose) = (s.late.min(0.1), pose.clone());
                    s.late = 0.0;
                    s.busy = Some(std::thread::spawn(move || {
                        place.step(time, &pose, does, at);
                        // A film asks for it when it takes a picture.
                        let mesh = if film { Mesh::default() } else { place.mesh() };
                        (place, mesh)
                    }));
                }
            }
            s.busy.is_some() || s.place.is_some()
        });
    }

    /// Whose skin has changed, and which of its vertices are no longer part of it.
    pub(super) fn news(&mut self) -> Vec<(usize, HashSet<u32>)> {
        let of = |i: usize| {
            let mine = self.all.iter().filter(move |s| s.prey == i && s.shown);
            // The thread may have it: then it is told the next time.
            mine.map(|s| s.place.as_ref().map(|p| p.hide.gone.clone())).collect::<Option<Vec<_>>>()
        };
        let known: Vec<_> = self.news.iter().filter_map(|&i| Some((i, of(i)?.concat().into_iter().collect()))).collect();
        for (i, _) in &known {
            self.news.remove(i);
        }
        known
    }

    /// All the places as one mesh, in the world.
    pub(super) fn mesh(&self) -> Mesh {
        let mut all = Mesh::default();
        for s in self.all.iter().filter(|s| s.shown) {
            let first = all.vertices.len() as u32;
            let now = s.place.as_ref().filter(|_| self.film.is_some()).map(|p| p.mesh());
            let mesh = now.as_ref().unwrap_or(&s.mesh);
            all.vertices.extend(&mesh.vertices);
            all.indices.extend(mesh.indices.iter().map(|i| first + i));
        }
        all
    }

    /// Grams bitten off so far, for the tests.
    #[cfg(test)]
    pub(super) fn had(&self) -> f32 {
        self.all.iter().filter_map(|s| s.place.as_ref()).map(|p| p.had).sum()
    }
}

/// The outside of a whole animal at rest, as it is drawn.
struct Skin {
    vertices: Vec<Vertex>,
}

fn square(p: Vec3) -> IVec3 {
    (p * 50.0).floor().as_ivec3()
}

impl Skin {
    fn of(pelt: &Pelt) -> Self {
        Self { vertices: pelt.mesh.vertices.clone() }
    }

    /// What of it lies under a wound.
    fn under(&self, wound: &Wound) -> Hide {
        let (middle, wide) = (wound.middle(), wound.wide);
        let place = |v: &Vertex| Vec3::from(v.position);
        // The skin of the patch is by where it is at rest.
        let layers = wound.layers();
        let skin = layers.iter().find(|l| l.tissue == Tissue::Skin);
        let points = skin.map_or(&[][..], |l| &l.points);
        let mut hide = Hide { gone: Vec::new(), near: HashMap::new(), look: Vec::new(), locks: Vec::new() };
        let mut i = 0;
        while i < self.vertices.len() {
            let v = &self.vertices[i];
            // The hairs of a lock are drawn by the shader: seven corners each.
            let lock = v.surface == COAT && v.uv[0] >= 10.0;
            let much = if lock { 7 } else { 1 };
            let at = place(v);
            if v.surface == COAT && at.distance(middle) < 1.3 * wide && wound.covers(at) {
                hide.gone.extend(i as u32..(i + much) as u32);
                if lock {
                    let near = points.iter().min_by(|a, b| a.rest.distance_squared(at).total_cmp(&b.rest.distance_squared(at)));
                    if let Some(c) = near
                        && let Ok(seven) = <[Vertex; 7]>::try_from(&self.vertices[i..i + 7])
                    {
                        hide.locks.push((c.on, seven));
                    }
                } else {
                    let k = hide.look.len() as u32;
                    hide.look.push((at, Vec2::from(v.uv), Vec3::from(v.hinge)));
                    hide.near.entry(square(at)).or_default().push(k);
                }
            }
            i += much;
        }
        hide
    }
}

impl Hide {
    /// How rough the skin is at a place at rest, how long its hair, and which way it lies.
    fn look(&self, rest: Vec3) -> (Vec2, Vec3) {
        let at = square(rest);
        let round = (-1..=1).flat_map(|x| (-1..=1).flat_map(move |y| (-1..=1).map(move |z| at + IVec3::new(x, y, z))));
        let near = round.filter_map(|c| self.near.get(&c)).flatten().map(|&i| self.look[i as usize]);
        let best = near.min_by(|a, b| a.0.distance_squared(rest).total_cmp(&b.0.distance_squared(rest)));
        best.or(self.look.first().copied()).map_or((Vec2::new(0.8, 0.0), Vec3::X), |l| (l.1, l.2))
    }
}

/// A place at rest in 64 bits, a sixteenth of a millimetre fine.
fn packed(p: Vec3) -> [u32; 2] {
    let [x, y, z] = ((p + 64.0) * 16_384.0).as_u64vec3().to_array().map(|k| k & 0x1f_ffff);
    let all = x | y << 21 | z << 42;
    [all as u32, (all >> 32) as u32]
}

impl Place {
    fn step(&mut self, dt: f32, pose: &Pose, does: Does, (at, turn): Teeth) {
        let w = &mut self.wound;
        let ground = &mut self.ground;
        ground.near(pose.joints.first().map_or(Vec3::ZERO, |j| j.1));
        if does != self.does {
            // The body may have been dragged a long way since: teeth close on it where it is now.
            w.step(1.0e-3, pose, None, &|p| ground.at(p));
            match does {
                Does::Nothing => w.lets_go(),
                Does::Holds => w.holds(at, turn),
                Does::Tears => {
                    w.lets_go();
                    w.bites(at, turn);
                }
            }
            self.does = does;
        }
        w.step(dt, pose, (does == Does::Tears).then_some((at, turn)), &|p| ground.at(p));
        if does == Does::Tears && w.loose() {
            self.had += w.eats();
            w.lets_go();
            self.gave = true;
        }
        let more = w.drops.len().saturating_sub(DROPS);
        w.drops.drain(..more);
    }

    fn mesh(&self) -> Mesh {
        let mut mesh = Mesh::default();
        for layer in self.wound.layers() {
            self.adds(&mut mesh, &layer);
        }
        for d in self.wound.drops.iter().filter(|d| !d.fell) {
            drop(&mut mesh, d.at, d.much);
        }
        let fell = self.wound.drops.iter().filter(|d| d.fell);
        puddle(&mut mesh, &self.ground, fell.map(|d| (d.at, d.much)));
        mesh
    }

    fn adds(&self, mesh: &mut Mesh, layer: &Layer) {
        let first = mesh.vertices.len() as u32;
        mesh.vertices.extend(layer.points.iter().map(|c| {
            // A film of blood of a twentieth of a millimetre is as smooth as water.
            let film = (c.wet / 5.0e-5).clamp(0.0, 1.0);
            let (dry, hair, grain) = match layer.tissue {
                Tissue::Skin => {
                    // Blood soaks between the hairs, which is drawn hair by hair: the way they lie is
                    // as much longer than 1 as there are twentieths of a millimetre of it.
                    let (look, grain) = self.hide.look(c.rest);
                    let soaked = (c.wet / 5.0e-5).clamp(0.0, 6.0);
                    return sore(&Corner { colour: c.bare, ..*c }, look.x, look.y, grain.normalize_or(Vec3::X) * (1.0 + soaked));
                }
                Tissue::Lining => (0.42, 0.0, Vec3::X),
                // Below 0 it is meat: then how far across its fibres, and along them.
                Tissue::Flesh => (0.36, -1.0, c.on.extend(c.rest.dot(self.wound.fibres()))),
                Tissue::Bone => (0.40, 0.0, Vec3::X),
                Tissue::Gut => (0.30, 0.0, Vec3::X),
            };
            sore(c, dry + (0.16 - dry) * film, hair, grain)
        }));
        mesh.indices.extend(layer.faces.iter().map(|i| first + i));
        if layer.tissue == Tissue::Skin && !self.hide.locks.is_empty() {
            self.grows(mesh, layer);
        }
    }

    /// The locks of the whole animal stand on its patch, as far as that is still there.
    fn grows(&self, mesh: &mut Mesh, skin: &Layer) {
        // By where they are on the patch, 24 squares a side.
        let of = |on: Vec2| ((on * 0.5 + 0.5) * 24.0).clamp(Vec2::ZERO, Vec2::splat(23.0)).as_uvec2();
        let mut faces: HashMap<[u32; 2], Vec<[u32; 3]>> = HashMap::new();
        for t in skin.faces.chunks_exact(3) {
            let on = [t[0], t[1], t[2]].map(|i| of(skin.points[i as usize].on));
            let (low, high) = (on[0].min(on[1]).min(on[2]), on[0].max(on[1]).max(on[2]));
            for x in low.x..=high.x {
                for y in low.y..=high.y {
                    faces.entry([x, y]).or_default().push([t[0], t[1], t[2]]);
                }
            }
        }
        for (on, seven) in &self.hide.locks {
            let mut near = faces.get(&of(*on).to_array()).into_iter().flatten();
            let Some((c, share)) = near.find_map(|t| {
                let c = t.map(|i| &skin.points[i as usize]);
                let (a, b, p) = (c[1].on - c[0].on, c[2].on - c[0].on, *on - c[0].on);
                let all = a.perp_dot(b);
                let (v, w) = (p.perp_dot(b) / all, a.perp_dot(p) / all);
                (all.abs() > 1e-9 && v >= -0.01 && w >= -0.01 && v + w <= 1.01).then_some((c, [1.0 - v - w, v, w]))
            }) else {
                continue;
            };
            let mix = |f: fn(&Corner) -> Vec3| (0..3).map(|k| f(c[k]) * share[k]).sum::<Vec3>();
            // How the skin under it has turned: its sides at rest and now.
            let frame = |f: fn(&Corner) -> Vec3| {
                let x = (f(c[1]) - f(c[0])).normalize_or(Vec3::X);
                let up = x.cross(f(c[2]) - f(c[0])).normalize_or(Vec3::Y);
                bevy_math::Mat3::from_cols(x, up, x.cross(up))
            };
            let turn = frame(|c| c.pos) * frame(|c| c.rest).transpose();
            let (rest, now) = (mix(|c| c.rest), mix(|c| c.pos));
            let wet: f32 = (0..3).map(|k| c[k].wet * share[k]).sum();
            let red = (wet / 4.0e-5).clamp(0.0, 0.92);
            let first = mesh.vertices.len() as u32;
            mesh.vertices.extend(seven.iter().map(|v| {
                let at = Vec3::from(v.position);
                let colour = Vec3::from(v.color).lerp(Vec3::new(0.045, 0.004, 0.003), red);
                let mut out = *v;
                out.surface = SORE;
                out.position = (now + turn * (at - rest)).to_array();
                out.normal = (turn * Vec3::from(v.normal)).to_array();
                out.color = colour.to_array();
                (out.hinge_axis, out.skin) = (0, packed(at));
                out
            }));
            mesh.indices.extend(foreplay_fauna::fur::FACES.iter().flatten().map(|&i| first + i));
        }
    }
}

fn sore(c: &Corner, rough: f32, hair: f32, grain: Vec3) -> Vertex {
    let mut v = Vertex::new(c.pos, c.normal, c.colour.to_array(), SORE);
    (v.uv, v.hinge, v.skin) = ([rough, hair], grain.to_array(), packed(c.rest));
    v
}

const BLOOD: [f32; 3] = [0.030, 0.0022, 0.0018];

/// A drop of blood in the air.
fn drop(mesh: &mut Mesh, at: Vec3, much: f32) {
    let ball = (much * 0.75 / std::f32::consts::PI).cbrt();
    let first = mesh.vertices.len() as u32;
    const N: u32 = 8;
    let round = (0..N).map(|i| i as f32 / N as f32 * std::f32::consts::TAU).map(|a| Vec3::new(a.cos(), 0.0, -a.sin()));
    for n in [Vec3::Y, Vec3::NEG_Y].into_iter().chain(round) {
        mesh.vertices.push(wet(at + n * ball, n, BLOOD));
    }
    for i in 0..N {
        let [a, b] = [first + 2 + i, first + 2 + (i + 1) % N];
        mesh.indices.extend([first, b, a, first + 1, a, b]);
    }
}

fn wet(at: Vec3, normal: Vec3, colour: [f32; 3]) -> Vertex {
    let mut v = Vertex::new(at, normal, colour, SORE);
    (v.uv, v.hinge, v.skin) = ([0.14, 0.0], [1.0, 0.0, 0.0], packed(Vec3::ZERO));
    v
}

/// The blood that lies on the ground: drops that touch are one puddle. Every one gives its share
/// to a grid, and where that is thick enough there is a skin of blood with a round edge.
fn puddle(mesh: &mut Mesh, ground: &Under, spots: impl Iterator<Item = (Vec3, f32)>) {
    const STEP: f32 = 0.003;
    // Thinner than this the ground has drunk it, and so high it stands at most: guesses.
    const LEAST: f32 = 1.2e-4;
    const HIGH: f32 = 0.0022;
    // How thick it is there, and how much of it lies how far above the land as we know it.
    let mut thick: HashMap<[i32; 2], [f32; 2]> = HashMap::new();
    for (at, much) in spots {
        // A drop runs out until it is a third of a millimetre thick.
        let r = 1.5 * (much / (std::f32::consts::PI * 3.0e-4)).sqrt().max(STEP);
        let off = at.y - ground.at(at);
        let [x, z] = [at.x, at.z].map(|k| (k / STEP).round() as i32);
        let n = (r / STEP).ceil() as i32;
        for (i, j) in (x - n..=x + n).flat_map(|i| (z - n..=z + n).map(move |j| (i, j))) {
            let q = (Vec2::new(i as f32, j as f32) * STEP).distance_squared(Vec2::new(at.x, at.z)) / (r * r);
            if q < 1.0 {
                let t = 3.0 * much / (std::f32::consts::PI * r * r) * (1.0 - q) * (1.0 - q);
                let to = thick.entry([i, j]).or_default();
                *to = [to[0] + t, to[1] + t * off];
            }
        }
    }
    let of = |i: i32, j: i32| thick.get(&[i, j]).map_or(0.0, |t| t[0]);
    let high = |t: f32| HIGH * (1.0 - (-(t - LEAST).max(0.0) / 3.0e-4).exp());
    let node = |i: i32, j: i32| {
        let p = Vec3::new(i as f32 * STEP, 0.0, j as f32 * STEP);
        let t = of(i, j);
        let off = thick.get(&[i, j]).map_or(0.0, |t| t[1] / t[0].max(1e-9));
        let rise = |a: [i32; 2], b: [i32; 2]| {
            let land = |k: [i32; 2]| ground.at(Vec3::new(k[0] as f32 * STEP, 0.0, k[1] as f32 * STEP));
            (land(b) - land(a) + high(of(b[0], b[1])) - high(of(a[0], a[1]))) / (2.0 * STEP)
        };
        let normal = Vec3::new(-rise([i - 1, j], [i + 1, j]), 1.0, -rise([i, j - 1], [i, j + 1])).normalize();
        (p.with_y(ground.at(p) + off + 0.0012 + high(t)), normal, t)
    };
    // In order, or the same puddle would be another mesh every time.
    let mut cells: Vec<[i32; 2]> = thick.iter().filter(|(_, t)| t[0] > LEAST).flat_map(|(&[i, j], _)| [[i, j], [i - 1, j], [i, j - 1], [i - 1, j - 1]]).collect();
    cells.sort_unstable();
    cells.dedup();
    let mut known: HashMap<[i32; 2], u32> = HashMap::new();
    for [i, j] in cells {
        let four = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
        let mut edge: Vec<u32> = Vec::with_capacity(8);
        for (k, &a) in four.iter().enumerate() {
            let b = four[(k + 1) % 4];
            let [ta, tb] = [a, b].map(|n| of(n[0], n[1]));
            if ta > LEAST {
                edge.push(*known.entry(a).or_insert_with(|| {
                    let (at, normal, t) = node(a[0], a[1]);
                    // Where it is thin more light comes back out of it.
                    let thin = (-t / 2.5e-4).exp();
                    mesh.vertices.push(wet(at, normal, BLOOD.map(|c| c * (1.0 + 2.5 * thin))));
                    mesh.vertices.len() as u32 - 1
                }));
            }
            if (ta > LEAST) != (tb > LEAST) {
                let [(p, n, _), (q, m, _)] = [a, b].map(|n| node(n[0], n[1]));
                let on = (LEAST - ta) / (tb - ta);
                // One that lies outside knows no height of its own.
                let (own, t) = if ta > LEAST { (p, ta) } else { (q, tb) };
                let at = p.lerp(q, on);
                let at = at.with_y(own.y - high(t) + ground.at(at) - ground.at(own));
                mesh.vertices.push(wet(at, n.lerp(m, on).normalize_or(Vec3::Y), BLOOD.map(|c| 2.6 * c)));
                edge.push(mesh.vertices.len() as u32 - 1);
            }
        }
        for k in 2..edge.len() {
            mesh.indices.extend([edge[0], edge[k - 1], edge[k]]);
        }
    }
}
