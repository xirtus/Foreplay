//! Living skin (`foreplay-skin`) on the people of the island: what the body
//! does and feels goes in, and every skin vertex carries folds, sweat, blood,
//! goosebumps and veins to the skin shader (`mat::PERSON_SKIN`, skin.wgsl).
//!
//! The player's skin is settled on a worker thread, because sliding and
//! folding cost about 10 ms: a frame takes the newest finished skin, one or
//! two frames old, and lays it on the body it draws.

use crate::mesh::{mat, Vertex};
use bevy_math::Vec3;
use foreplay_gameplay::{AnimState, AvatarMode};
use foreplay_people::living::{SkinControls, SkinVertex};
use foreplay_people::{LivingSkin, Person, PersonMesh, Region};
use foreplay_skin::wrinkle::Fold;
use foreplay_skin::{Drive, Surroundings, Vitals};
use std::f32::consts::TAU;
use std::sync::{mpsc, Arc};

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
    done: mpsc::Receiver<(Settled, Vitals)>,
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
            done,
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
        self.owed += self.last_t.map_or(0.0, |l| (t - l).clamp(0.0, 0.25));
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
        let got = if wait { self.done.recv().ok() } else { self.done.try_recv().ok() };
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

/// What stays the same from frame to frame of a person's skin.
pub struct SkinCoat {
    /// Rest place of each welded vertex.
    rest: Vec<Vec3>,
    /// 1 where cloth or shoes cover the welded vertex.
    cloth: Vec<f32>,
    /// Pigment, 0 fair .. 1 deep.
    melanin: f32,
}

impl SkinCoat {
    pub fn new(person: &Person, melanin: f32) -> Self {
        Self {
            rest: person.rest_skin().iter().map(|p| Vec3::from(*p)).collect(),
            cloth: person.regions().iter().map(|r| f32::from(u8::from(!matches!(r, Region::Skin | Region::Hair)))).collect(),
            melanin,
        }
    }

    /// `body` with `skin` laid on it, ready for the shader. `indices` are the
    /// triangles of `m` to draw; folded ones get vertices of their own.
    pub fn dress(&self, m: &PersonMesh, colors: &[[f32; 3]], indices: &[u32], skin: Option<&GameSkin>) -> (Vec<Vertex>, Vec<u32>) {
        let now = skin.map(|s| &s.now).filter(|n| !n.folds.is_empty());
        let shown = |f: &SkinVertex| {
            // Pigment hides most of a flush.
            let blood = if f.flush > 0.0 { 1.75 * (1.0 - 0.6 * self.melanin) * f.flush } else { 0.9 * f.flush };
            blood + 0.7 * f.nip
        };
        let base: Vec<Carried> = m
            .source
            .iter()
            .map(|&v| {
                let v = v as usize;
                let look = now.map(|n| n.look[v]).unwrap_or_default();
                Carried { rest: self.rest[v], cloth: self.cloth[v], flush: shown(&look), water: look.water, goose: look.goose, veins: look.veins, ..Carried::default() }
            })
            .collect();
        let pack = |i: usize, c: &Carried| c.vertex(m.positions[i], m.normals[i], colors[i]);
        let mut vertices: Vec<Vertex> = base.iter().enumerate().map(|(i, c)| pack(i, c)).collect();
        let Some(now) = now else { return (vertices, indices.to_vec()) };
        let mut out = Vec::with_capacity(indices.len());
        for t in indices.chunks_exact(3) {
            let at = [0, 1, 2].map(|k| t[k] as usize);
            let v = at.map(|i| m.source[i] as usize);
            let f = v.map(|v| now.folds[v]);
            let bare = v.map(|v| 1.0 - self.cloth[v]);
            // A triangle whose corners share a vertex (nails, finger ends) has no folds.
            let whole = v[0] != v[1] && v[1] != v[2] && v[2] != v[0];
            let phases = (whole && (0..3).any(|k| f[k].height * bare[k] > FLAT)).then(|| phases(&f, v.map(|v| self.rest[v]))).flatten();
            let Some(phases) = phases else {
                out.extend_from_slice(t);
                continue;
            };
            for k in 0..3 {
                let wide = TAU / Vec3::from(f[k].wave).length().max(1.0);
                let c = Carried { phase: phases[k], corner: k as u32, height: f[k].height * bare[k], wide, ..base[at[k]] };
                out.push(vertices.len() as u32);
                vertices.push(pack(at[k], &c));
            }
        }
        (vertices, out)
    }
}

/// The fold phase of all three corners at each corner. Within the triangle
/// they run straight, so the shader finds [`foreplay_skin::Wrinkles::relief`]
/// from them exactly. None when the folds are too fine for the triangle.
fn phases(f: &[Fold; 3], rest: [Vec3; 3]) -> Option<[[f32; 3]; 3]> {
    let wave = f.map(|f| Vec3::from(f.wave));
    let mut at = [[0.0; 3]; 3];
    for k in 0..3 {
        let sign = if wave[k].dot(wave[0]) < 0.0 { -1.0 } else { 1.0 };
        for (j, at) in at.iter_mut().enumerate() {
            at[k] = sign * (f[k].phase.rem_euclid(TAU) + wave[k].dot(rest[j] - rest[k]));
            if at[k].abs() >= PHASE {
                return None;
            }
        }
    }
    Some(at)
}

/// What one vertex carries to the skin shader.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Carried {
    rest: Vec3,
    /// Fold phases of the triangle's three corners here.
    phase: [f32; 3],
    corner: u32,
    /// Trough-to-crest, metres.
    height: f32,
    /// Distance between folds, metres.
    wide: f32,
    /// -1 drained .. 3 deep flush.
    flush: f32,
    water: f32,
    goose: f32,
    veins: f32,
    cloth: f32,
}

/// A 16-bit and an 8-bit number, both 0..1, as one whole number that `f32`
/// keeps exactly.
fn two(wide: f32, narrow: u32) -> f32 {
    let w = (wide.clamp(0.0, 1.0) * 65535.0).round() as u32;
    (w * 256 + narrow.min(255)) as f32
}

fn byte(x: f32) -> u32 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u32
}

impl Carried {
    /// skin.wgsl `skin_carried` reads this back.
    fn vertex(&self, pos: [f32; 3], normal: [f32; 3], c: [f32; 3]) -> Vertex {
        let rest = self.rest / (2.0 * REST) + 0.5;
        let phase = self.phase.map(|p| p / (2.0 * PHASE) + 0.5);
        let wide = ((self.wide.max(0.001) / 0.001).log2() / 6.5).clamp(0.0, 1.0);
        let last = self.corner | (((wide * 31.0).round() as u32) << 2) | (u32::from(self.cloth > 0.5) << 7);
        Vertex {
            pos,
            normal,
            uv: [two(rest.x, byte((self.flush + 1.0) / 4.0)), two(rest.y, byte((self.water / WETTEST).max(0.0).sqrt()))],
            color: [c[0], c[1], c[2], two(rest.z, byte(self.goose / 1.5))],
            mat: mat::PERSON_SKIN,
            aux: two(phase[0], byte(self.veins / 1.5)),
            wind: two(phase[1], byte((self.height / DEEPEST).max(0.0).sqrt())),
            ao: two(phase[2], last),
        }
    }
}

#[cfg(test)]
mod tests;
