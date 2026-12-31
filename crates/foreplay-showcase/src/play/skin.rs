//! Living skin (`foreplay-skin`) on the people of the island: what the body
//! does and feels goes in, and every skin vertex carries folds, sweat, blood,
//! goosebumps and veins to the skin shader (`mat::PERSON_SKIN`, skin.wgsl).
//!
//! The player's skin is settled on a worker thread, because sliding and
//! folding cost about 10 ms: a frame takes the newest finished skin, one or
//! two frames old, and lays it on the body it draws.

use super::gash::{self, Gash, Tissue};
use super::marks::{self, Mark};
use crate::mesh::{mat, Vertex};
use crate::workers;
use bevy_math::Vec3;
use foreplay_gameplay::{AnimState, AvatarMode};
use foreplay_persona::aging::CreaseTable;
use foreplay_people::living::{SkinControls, SkinVertex};
use foreplay_people::basis::Basis;
use foreplay_people::{LivingSkin, Person, PersonMesh, Region};
use foreplay_skin::wrinkle::Fold;
use foreplay_skin::{Drive, Surroundings, Vitals};
use std::f32::consts::TAU;
use std::sync::{mpsc, Arc, Mutex, OnceLock};

/// Folds shallower than this are left out, metres.
const FLAT: f32 = 0.000_05;
/// Deepest fold a vertex can carry, metres.
pub const DEEPEST: f32 = 0.012;
/// Most water a vertex can carry, g/m^2.
pub const WETTEST: f32 = 100.0;
/// Phases are carried from `-PHASE` to `PHASE` radians.
pub const PHASE: f32 = 64.0;
/// Rest places are carried from `-REST` to `REST` metres.
pub const REST: f32 = 2.6;

/// A person's surface veins as the shader reads them ([`foreplay_skin::VeinMap::table`]).
pub type VeinTable = Arc<Vec<[f32; 4]>>;

/// Somebody's wrinkles in one frame.
#[derive(Clone)]
pub struct Wrinkled {
    /// Their place in the renderer, 1 to [`crate::render::WRINKLED`].
    pub who: usize,
    pub table: Arc<CreaseTable>,
    /// How the face folds them now ([`CreaseTable::face`]).
    pub face: [[f32; 4]; 4],
}

/// The skin after one [`LivingSkin::settle`].
#[derive(Default)]
struct Settled {
    /// How far each vertex slid over the body.
    slid: Vec<Vec3>,
    folds: Vec<Fold>,
    look: Vec<SkinVertex>,
}

struct Job {
    body: Vec<[f32; 3]>,
    dt: f32,
    drive: Drive,
    around: Surroundings,
    controls: SkinControls,
}

/// The living skin of one person, settled on its own thread.
pub struct GameSkin {
    pub controls: SkinControls,
    /// What the person does now.
    pub drive: Drive,
    /// Air, rain and clothes.
    pub around: Surroundings,
    /// Body time against game time: real people need minutes to sweat, a
    /// chase in a game is over in one.
    pub pace: f32,
    /// Waits for every frame's own skin (films and stills).
    pub in_step: bool,
    pub veins: VeinTable,
    jobs: mpsc::Sender<Job>,
    /// Locked only so that a person can be drawn from several threads.
    done: Mutex<mpsc::Receiver<(Settled, Vitals)>>,
    vitals: Vitals,
    now: Settled,
    /// Game time the worker has not been given yet.
    owed: f32,
    busy: bool,
    last_t: Option<f32>,
}

impl GameSkin {
    /// Rested skin for `person` (about 150 ms: use a worker thread).
    pub fn new(person: &Person) -> Self {
        let mut skin = LivingSkin::new(person);
        let mut veins = skin.veins.table();
        // Fat hides veins; about this much lies over them.
        veins[0][3] = 0.35 * person.recipe.body_fat.max(0.04).powi(2) * 0.09;
        let vitals = skin.vitals.clone();
        let (jobs, todo) = mpsc::channel::<Job>();
        let (tx, done) = mpsc::channel();
        std::thread::Builder::new()
            .name("living-skin".into())
            .spawn(move || {
                while let Ok(j) = todo.recv() {
                    skin.controls = j.controls;
                    // Long gaps in steps the body model is happy with.
                    let n = (j.dt / 0.25).ceil().max(1.0);
                    for _ in 0..n as u32 {
                        skin.vitals.step(j.dt / n, &j.drive, &j.around);
                    }
                    let slid = skin.settle(&j.body).iter().zip(&j.body).map(|(a, b)| Vec3::from(*a) - Vec3::from(*b)).collect();
                    let s = Settled { slid, folds: skin.folds.folds.clone(), look: skin.look() };
                    if tx.send((s, skin.vitals.clone())).is_err() {
                        return;
                    }
                }
            })
            .ok();
        Self {
            controls: SkinControls::default(),
            drive: Drive::REST,
            around: Surroundings::mild(),
            pace: 5.0,
            in_step: false,
            veins: Arc::new(veins),
            jobs,
            done: Mutex::new(done),
            vitals,
            now: Settled::default(),
            owed: 0.0,
            busy: false,
            last_t: None,
        }
    }

    /// Heart, breath and heat as of the newest skin.
    pub fn vitals(&self) -> &Vitals {
        &self.vitals
    }

    /// Hands `body` to the worker if it is free, and lays the newest skin on it.
    pub fn lay(&mut self, body: &mut [[f32; 3]], t: f32) {
        self.owed += self.last_t.map_or(0.0, |l| (t - l).clamp(0.0, 1.0));
        self.last_t = Some(t);
        self.take(false);
        if !self.busy {
            let dt = std::mem::take(&mut self.owed) * self.pace;
            let job = Job { body: body.to_vec(), dt, drive: self.drive, around: self.around, controls: self.controls };
            self.busy = self.jobs.send(job).is_ok();
        }
        if self.in_step {
            self.take(true);
        }
        for (p, d) in body.iter_mut().zip(&self.now.slid) {
            *p = (Vec3::from(*p) + *d).into();
        }
    }

    fn take(&mut self, wait: bool) {
        if !self.busy {
            return;
        }
        let Ok(done) = self.done.get_mut() else { return };
        let got = if wait { done.recv().ok() } else { done.try_recv().ok() };
        if let Some((s, v)) = got {
            (self.now, self.vitals, self.busy) = (s, v, false);
        }
    }

    /// Lets the body live for `seconds` of its own time, for a scene that
    /// starts after a long run or a cold night.
    pub fn live(&mut self, body: &[[f32; 3]], seconds: f32) {
        self.take(true);
        let job = Job { body: body.to_vec(), dt: seconds, drive: self.drive, around: self.around, controls: self.controls };
        self.busy = self.jobs.send(job).is_ok();
        self.take(true);
    }
}

/// How hard the body works at what the avatar does.
pub fn drive(a: &AnimState) -> Drive {
    let busy = if a.action >= 0.0 && matches!(a.action_id, 1..=3) { 0.7 } else { 0.0 };
    let mut d = match a.mode {
        AvatarMode::Walk | AvatarMode::Sprint | AvatarMode::Crouch | AvatarMode::Slide | AvatarMode::Air => {
            // Uphill costs more than the speed alone.
            let mut d = Drive::run(a.speed);
            d.oxygen += 0.9 * a.velocity.y.clamp(0.0, 4.0) * f32::from(u8::from(a.grounded)) * 60.0;
            d
        }
        AvatarMode::Climb => Drive::work(0.8),
        AvatarMode::Swim | AvatarMode::Dive => Drive::work(0.2 + 0.4 * a.speed),
        AvatarMode::Paddle => Drive::work(0.6),
        AvatarMode::Surf | AvatarMode::Skate | AvatarMode::Grind => Drive::work(0.4),
        AvatarMode::Wingsuit | AvatarMode::Parachute => Drive { airflow_ms: a.speed.min(12.0), fear: 0.5, ..Drive::REST },
        _ => Drive::REST,
    };
    d.oxygen = d.oxygen.max(Drive::work(busy).oxygen);
    d
}

/// The air and water around someone outdoors. `rain`, `night` 0..1;
/// `soaked` 0..1 is how much of them is under water.
pub fn outdoors(rain: f32, night: f32, wind_ms: f32, soaked: f32) -> Surroundings {
    let mut s = Surroundings::at(25.0 - 7.0 * night - 5.0 * rain);
    s.humidity = 0.55 + 0.35 * rain;
    // Bodies feel a third of the wind measured high up.
    s.wind_ms = 0.15 + 0.35 * wind_ms;
    s.rain = 0.9 * rain + 40.0 * soaked;
    s
}

/// Somebody's open wounds, cut on a thread of their own.
struct Wounds {
    /// Which, on the left or not, and how old: fresh, washed or dry.
    of: Vec<(gash::Kind, bool, u8)>,
    done: Arc<OnceLock<Laid>>,
}

struct Laid {
    gashes: Vec<Gash>,
    /// The triangles of the skin that they leave.
    skin: Vec<u32>,
}

/// What stays the same from frame to frame of a person's skin and clothes.
pub struct SkinCoat {
    /// Rest place of each vertex of [`Person::skin`].
    rest: Vec<Vec3>,
    /// Rest place of each vertex drawn (real hands have their own).
    drawn: Vec<Vec3>,
    /// How much cloth or shoe lies over each vertex of the skin, 0..1; the hem
    /// runs where it is a half.
    cloth: Vec<f32>,
    /// Each drawn vertex, with the parts that never change filled in.
    fixed: Vec<Packed>,
    /// The vertex of the skin that each drawn vertex goes with.
    source: Vec<u32>,
    /// Pigment, 0 fair .. 1 deep.
    melanin: f32,
    /// How each drawn vertex was before [`Self::marked`] changed it, and how far it stands out now.
    whole: Vec<(u32, Packed)>,
    swollen: Vec<f32>,
    /// Shown until those that take their place are cut.
    wounds: Vec<Wounds>,
    /// How much blood shows when no [`GameSkin`] says it, -1 drained .. 3 deep.
    pub blood: f32,
}

/// Blood under the skin of somebody well and at rest outdoors.
pub const ROSY: f32 = 0.25;

impl SkinCoat {
    /// `skin` is the colour of the bare skin at every vertex drawn, also under
    /// the clothes.
    pub fn new(person: &Person, skin: &[[f32; 3]], melanin: f32) -> Self {
        let rest = person.rest_skin();
        let m = person.mesh(&rest);
        let regions = person.regions();
        let part = |want: &[Region]| -> Vec<f32> { regions.iter().map(|r| f32::from(u8::from(want.contains(r)))).collect() };
        let near = neighbours(rest.len(), person.triangles());
        // Hems follow the triangles; blurred, they run smoothly between them.
        let cloth = blur(part(&[Region::Top, Region::Bottom, Region::Shoes]), &near);
        let lower = blur(part(&[Region::Bottom]), &near);
        let knee = person.rest_height() * 0.27;
        let o = &person.outfit;
        let fixed = (0..m.source.len())
            .map(|i| {
                let v = m.source[i] as usize;
                // Trousers meet the shirt at the top and the shoes below.
                let other = if rest[v][1] > knee { o.top } else { o.shoes };
                let mut p = Packed::default();
                p.place(m.positions[i].into());
                p.cloth(cloth[v], lower[v]);
                for (k, c) in [skin[i], other, o.bottom].into_iter().enumerate() {
                    p.colour(k, c);
                }
                p
            })
            .collect();
        Self { rest: rest.iter().map(|p| Vec3::from(*p)).collect(), drawn: m.positions.iter().map(|p| Vec3::from(*p)).collect(), cloth, fixed, source: m.source, melanin, whole: Vec::new(), swollen: Vec::new(), wounds: Vec::new(), blood: ROSY }
    }

    /// Waits until every open wound is cut: for stills.
    pub fn wait(&self) {
        self.wounds.iter().for_each(|w| drop(w.done.wait()));
    }

    /// Cuts the open wounds among `marks` out of the skin with triangles `indices`.
    fn wounded(&mut self, marks: &[Mark], indices: &[u32], on: &[Vec3]) {
        let of: Vec<_> = marks
            .iter()
            .filter_map(|m| match m.kind {
                marks::Kind::Open(k) => Some((k, m.left, if m.days < 0.08 { 0 } else if m.days < 0.7 { 1 } else { 2 })),
                _ => None,
            })
            .collect();
        if of.is_empty() {
            self.wounds.clear();
            return;
        }
        if self.wounds.last().is_some_and(|w| w.of == of) {
            return;
        }
        let places: Vec<_> = of
            .iter()
            .filter_map(|&(kind, left, age)| {
                let (middle, out, along, round) = marks::Places::new(left).open(kind);
                // The skin that is furthest out there.
                let i = (0..on.len()).filter(|&i| (on[i] - middle).reject_from(out).length() < 0.008 && (on[i] - middle).length() < 0.09).max_by(|&a, &b| (on[a] - middle).dot(out).total_cmp(&(on[b] - middle).dot(out)))?;
                (self.cloth[self.source[i] as usize] < 0.1).then_some((kind, gash::Place { middle: self.drawn[i], out, along, round }, [0.02, 0.3, 1.5][usize::from(age)]))
            })
            .collect();
        let done = Arc::new(OnceLock::new());
        let (tell, at, tris) = (done.clone(), self.drawn.clone(), indices.to_vec());
        let work = move || {
            let gashes: Vec<Gash> = places.iter().filter_map(|&(kind, place, days)| Gash::new(kind, &at, &tris, place, place.along, days)).collect();
            let skin = tris.as_chunks::<3>().0.iter().filter(|t| !gashes.iter().any(|g| g.instead.contains(*t))).flatten().copied().collect();
            tell.set(Laid { gashes, skin }).ok();
        };
        if std::thread::Builder::new().name("wounds".into()).spawn(work).is_ok() {
            // Only the newest that is done is shown.
            self.wounds.drain(..self.wounds.iter().rposition(|w| w.done.get().is_some()).unwrap_or(0));
            self.wounds.push(Wounds { of, done });
        }
    }

    /// Shows `marks` on the bare skin with triangles `indices` from now on, instead of those before.
    pub fn marked(&mut self, marks: &[Mark], indices: &[u32]) {
        for (i, was) in self.whole.drain(..).rev() {
            // The other words may have changed since.
            for k in [5, 6, 7] {
                self.fixed[i as usize].0[k] = was.0[k];
            }
        }
        self.swollen.clear();
        if marks.is_empty() {
            self.wounds.clear();
            return;
        }
        let shared = &Basis::builtin().base;
        // Hands have more points than the shared body: theirs lie beside the one they go with.
        let on: Vec<Vec3> = self.source.iter().zip(&self.drawn).map(|(&v, p)| Vec3::from(shared[v as usize]) + *p - self.rest[v as usize]).collect();
        self.wounded(marks, indices, &on);
        self.swollen = vec![0.0; on.len()];
        let covers = marks.iter().any(|m| matches!(m.kind, marks::Kind::Dressing | marks::Kind::Plaster | marks::Kind::Bandage));
        for (i, t) in marks::touches(marks, &on).into_iter().enumerate() {
            let cloth = self.cloth[self.source[i] as usize];
            if covers && cloth < 0.01 && t.cover <= 0.01 {
                // The colour of the shirt must not run into the edge of the plaster.
                self.whole.push((i as u32, self.fixed[i]));
                self.fixed[i].0[7] &= !0xff_ffff;
                self.fixed[i].colour(1, t.cover());
            }
            if t.is_nothing() || cloth > 0.4 {
                continue;
            }
            self.swollen[i] = t.out;
            let p = &mut self.fixed[i];
            self.whole.push((i as u32, *p));
            let colour = t.on(p.colour_of(0).into()).to_array();
            p.0[6] &= !0xff_ffff;
            p.colour(0, colour);
            if t.cover > 0.01 {
                p.0[5] &= !0x3ff;
                p.cloth(t.cover, 0.0);
                p.0[7] &= !0xff_ffff;
                p.colour(1, t.cover());
            }
        }
    }

    /// Draws the wrinkles in place `who` ([`Wrinkled::who`]) on this skin; 0 for none.
    pub fn wrinkle(&mut self, who: usize) {
        for p in &mut self.fixed {
            p.0[4] = p.0[4] & !0b11100 | (who as u32 & 7) << 2;
        }
    }

    /// `positions` and `normals` ([`Person::surface`]) ready for the shader, with what `skin` shows now. `indices` are the
    /// triangles to draw; folded ones get vertices of their own.
    pub fn dress(&self, (positions, normals): (&[[f32; 3]], &[[f32; 3]]), indices: &[u32], skin: Option<&GameSkin>, near: bool) -> (Vec<Vertex>, Vec<u32>) {
        let Some(open) = self.wounds.iter().rev().find_map(|w| w.done.get()) else { return self.whole_skin((positions, normals), indices, skin) };
        let (mut vertices, mut out) = self.whole_skin((positions, normals), &open.skin, skin);
        for g in &open.gashes {
            let g = g.far.as_deref().filter(|_| !near).unwrap_or(g);
            let first = vertices.len() as u32;
            vertices.extend(g.corners.iter().map(|c| {
                let on = c.on.map(|i| i as usize);
                let mix = |of: &dyn Fn(usize) -> Vec3| (0..3).map(|k| of(on[k]) * c.share[k]).sum::<Vec3>();
                let n = mix(&|i| normals[i].into()).normalize_or(Vec3::Y);
                let f = gash::frame(on.map(|i| positions[i].into()), n);
                let (at, facing) = (mix(&|i| positions[i].into()) + f * c.off, (f * c.normal).normalize_or(n));
                match c.tissue {
                    Tissue::Skin(taken, wet) => {
                        let mut p = Packed::default();
                        p.place(mix(&|i| self.drawn[i]));
                        p.colour(0, (mix(&|i| self.fixed[i].colour_of(0).into()) * (-taken).exp()).to_array());
                        // Blood shines.
                        p.look(self.blood, &SkinVertex { water: 26.0 * wet, ..SkinVertex::default() });
                        p.vertex(at.to_array(), facing.to_array())
                    }
                    Tissue::Raw(c, on, meat) => Vertex { pos: at.to_array(), normal: facing.to_array(), uv: on.to_array(), color: [c.x, c.y, c.z, 1.0], mat: mat::FLESH, aux: meat, wind: 0.0, ao: 1.0 },
                }
            }));
            out.extend(g.faces.iter().flatten().map(|i| first + i));
        }
        (vertices, out)
    }

    fn whole_skin(&self, (positions, normals): (&[[f32; 3]], &[[f32; 3]]), indices: &[u32], skin: Option<&GameSkin>) -> (Vec<Vertex>, Vec<u32>) {
        let place = |i: usize, p: &Packed| {
            let out = self.swollen.get(i).copied().unwrap_or(0.0);
            p.vertex((Vec3::from(positions[i]) + Vec3::from(normals[i]) * out).to_array(), normals[i])
        };
        let Some(now) = skin.map(|s| &s.now).filter(|n| !n.folds.is_empty()) else {
            let mut calm = Packed::default();
            calm.look(self.blood, &SkinVertex::default());
            return (workers::list(self.fixed.len(), |i| place(i, &self.fixed[i].and(&calm))), indices.to_vec());
        };
        let looks: Vec<Packed> = workers::list(now.look.len(), |i| {
            let f = &now.look[i];
            // Pigment hides most of a flush.
            let blood = if f.flush > 0.0 { 1.75 * (1.0 - 0.6 * self.melanin) * f.flush } else { 0.9 * f.flush };
            let mut p = Packed::default();
            p.look(blood + 0.7 * f.nip, f);
            p
        });
        let live = |i: usize| self.fixed[i].and(&looks[self.source[i] as usize]);
        // A share of the triangles, and the vertices folded ones among them get: numbered from the
        // end of the others.
        let whole = positions.len() as u32;
        let share = |tris: &[u32]| {
            let (mut own, mut out) = (Vec::new(), Vec::with_capacity(tris.len()));
            for t in tris.chunks_exact(3) {
                let at = [0, 1, 2].map(|k| t[k] as usize);
                let v = at.map(|i| self.source[i] as usize);
                let deep = v.map(|v| now.folds[v].height * (1.0 - 2.0 * self.cloth[v]).max(0.0));
                // A triangle whose corners share a vertex (nails, finger ends) has no folds.
                let apart = v[0] != v[1] && v[1] != v[2] && v[2] != v[0];
                let phases = (apart && deep.iter().any(|d| *d > FLAT)).then(|| phases(&v.map(|v| now.folds[v]), v.map(|v| self.rest[v]), at.map(|i| self.drawn[i]))).flatten();
                let Some(phases) = phases else {
                    out.extend_from_slice(t);
                    continue;
                };
                for k in 0..3 {
                    let mut p = live(at[k]);
                    p.fold(phases[k], k as u32, deep[k], TAU / Vec3::from(now.folds[v[k]].wave).length().max(1.0));
                    out.push(whole + own.len() as u32);
                    own.push(place(at[k], &p));
                }
            }
            (own, out)
        };
        let shares: Vec<&[u32]> = indices.chunks(3 * 2048).collect();
        let shares = workers::each(&shares, |s| share(s));
        let folded = shares.iter().map(|(own, _)| own.len()).sum();
        let mut vertices: Vec<Vertex> = workers::list_and(positions.len(), folded, |i| place(i, &live(i)));
        let mut out = Vec::with_capacity(indices.len());
        for (own, tris) in shares {
            let before = vertices.len() as u32 - whole;
            out.extend(tris.iter().map(|&i| if i < whole { i } else { i + before }));
            vertices.extend(own);
        }
        (vertices, out)
    }
}

fn neighbours(n: usize, tris: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let mut near = vec![Vec::new(); n];
    for t in tris {
        for k in 0..3 {
            near[t[k] as usize].push(t[(k + 1) % 3]);
        }
    }
    near
}

fn blur(mut x: Vec<f32>, near: &[Vec<u32>]) -> Vec<f32> {
    for _ in 0..5 {
        x = (0..x.len()).map(|i| 0.4 * x[i] + 0.6 / near[i].len().max(1) as f32 * near[i].iter().map(|&j| x[j as usize]).sum::<f32>()).collect();
    }
    x
}

/// The fold phase of all three corners at each corner. Within the triangle
/// they run straight, so the shader finds [`foreplay_skin::Wrinkles::relief`]
/// from them exactly. None when the folds are too fine for the triangle.
///
/// `rest`: where the folds are known; `drawn`: the corners themselves.
fn phases(f: &[Fold; 3], rest: [Vec3; 3], drawn: [Vec3; 3]) -> Option<[[f32; 3]; 3]> {
    let wave = f.map(|f| Vec3::from(f.wave));
    let mut at = [[0.0; 3]; 3];
    for k in 0..3 {
        let sign = if wave[k].dot(wave[0]) < 0.0 { -1.0 } else { 1.0 };
        for (j, at) in at.iter_mut().enumerate() {
            at[k] = sign * (f[k].phase.rem_euclid(TAU) + wave[k].dot(drawn[j] - rest[k]));
            if at[k].abs() >= PHASE {
                return None;
            }
        }
    }
    Some(at)
}

/// What one vertex carries to the skin shader, in nine whole numbers of 24
/// bits, which `f32` keeps exactly: the vertex format has no other room.
/// skin.wgsl `skin_carried` reads it back.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Packed([u32; 9]);

impl Packed {
    /// Writes `x` (0..1) as `bits` bits from bit `at` up of number `word`.
    fn put(&mut self, word: usize, at: u32, bits: u32, x: f32) {
        let most = (1u32 << bits) - 1;
        self.0[word] |= ((x.clamp(0.0, 1.0) * most as f32).round() as u32) << at;
    }

    fn place(&mut self, rest: Vec3) {
        for (k, x) in rest.to_array().into_iter().enumerate() {
            self.put(k, 8, 16, x / (2.0 * REST) + 0.5);
        }
    }

    /// `flush`: -1 drained .. 3 deep.
    fn look(&mut self, flush: f32, l: &SkinVertex) {
        self.put(0, 0, 8, (flush + 1.0) / 4.0);
        self.put(1, 0, 8, (l.water / WETTEST).max(0.0).sqrt());
        self.put(3, 5, 6, l.goose / 1.5);
        self.put(4, 5, 6, l.veins / 1.5);
    }

    /// `corner` of a folded triangle: the phases of all three there, the depth
    /// and the distance between folds, metres.
    fn fold(&mut self, phases: [f32; 3], corner: u32, height: f32, wide: f32) {
        for (k, p) in phases.into_iter().enumerate() {
            self.put(3 + k, 11, 13, p / (2.0 * PHASE) + 0.5);
        }
        self.put(2, 0, 8, (height / DEEPEST).max(0.0).sqrt());
        self.put(3, 0, 5, (wide.max(0.001) / 0.001).log2() / 6.5);
        self.0[4] |= corner;
    }

    /// Cloth over skin, and trousers over the other cloth.
    fn cloth(&mut self, cloth: f32, lower: f32) {
        self.put(5, 0, 5, cloth);
        self.put(5, 5, 5, lower);
    }

    /// 0 skin, 1 shirt or shoes, 2 trousers.
    fn colour(&mut self, k: usize, c: [f32; 3]) {
        for (i, x) in c.into_iter().enumerate() {
            self.put(6 + k, 8 * i as u32, 8, x.max(0.0).sqrt());
        }
    }

    fn colour_of(&self, k: usize) -> [f32; 3] {
        std::array::from_fn(|i| ((self.0[6 + k] >> (8 * i) & 0xff) as f32 / 255.0).powi(2))
    }

    fn and(&self, o: &Self) -> Self {
        Self(std::array::from_fn(|k| self.0[k] | o.0[k]))
    }

    fn vertex(&self, pos: [f32; 3], normal: [f32; 3]) -> Vertex {
        let [a, b, c, d, e, f, g, h, i] = self.0.map(|x| x as f32);
        Vertex { pos, normal, uv: [a, b], color: [c, d, e, f], mat: mat::PERSON_SKIN, aux: g, wind: h, ao: i }
    }
}

#[cfg(test)]
mod tests;
