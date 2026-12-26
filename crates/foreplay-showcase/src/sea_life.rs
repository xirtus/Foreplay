// SPDX-License-Identifier: GPL-3.0-only
//! What lives on the reef round the glass tunnel: corals and reef rock from `foreplay-reef`, and
//! fish, hammerheads, rays, stars and urchins from `foreplay-fauna`.
//!
//! `data/sea_life.json` names a builder's piece for every name that `marine.rs` places, so another
//! piece or a newer builder takes over by changing one line there.
//!
//! There are thousands of fish, so none is posed on its own. One of each kind swims by Instinct
//! while it is baked, and every vertex keeps the first harmonic of its own path through one beat;
//! the shader plays that back ([`mat::SWIMMER`]).

use crate::cave::file;
use crate::mesh::{Mesh, Vertex, mat};
use crate::trees::Steps;
use bevy_math::{Quat, Vec3};
use foreplay_fauna::{Body, Pose, batray, bony, hammerhead, tide};
use foreplay_reef::{Coral, CoralSpec, Form, Piece, ReefSpec, SettleSpec, coral, reef_rock, settle};
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::TAU;

const ROLES: &str = include_str!("../data/sea_life.json");

/// From how many metres on each step is drawn. Water hides what is further off than the last.
const CORAL: [f32; 5] = [0.0, 2.5, 8.0, 24.0, 100.0];
const ROCK: [f32; 5] = [0.0, 5.0, 16.0, 45.0, 260.0];
const SMALL: [f32; 4] = [0.0, 2.5, 8.0, 45.0];
const FISH: [f32; 5] = [0.0, 1.2, 4.5, 11.0, 70.0];
const LARGE: [f32; 5] = [0.0, 6.0, 18.0, 50.0, 220.0];

#[derive(Debug, Deserialize)]
struct Role {
    what: String,
    #[serde(default)]
    seed: u64,
    size: Option<[f32; 3]>,
}

/// A coral that grows on a reef rock, in the space of the rock.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct Perch {
    /// Its number in [`Coral::ALL`].
    pub coral: u32,
    /// Chooses among the pieces of its kind.
    pub pick: u32,
    pub at: [f32; 3],
    /// x, y, z, w.
    pub turn: [f32; 4],
    pub scale: f32,
}

/// All that lives there.
#[derive(Debug, Default)]
pub struct Sea {
    /// Every piece by its name, finest first, each from so many metres on, the last one empty.
    pub pieces: BTreeMap<String, Steps>,
    /// The corals on each reef rock, largest first.
    pub perches: BTreeMap<String, Vec<Perch>>,
}

/// How many corals a rock carries at most.
const PERCHES: usize = 14;

/// The names of the pieces that grow a kind of coral.
#[must_use]
pub fn corals(coral: u32) -> Vec<String> {
    let slug = slug(Coral::ALL[coral as usize]);
    roles().into_iter().filter(|(_, r)| r.what == slug).map(|(name, _)| name).collect()
}

fn roles() -> BTreeMap<String, Role> {
    serde_json::from_str(ROLES).expect("data/sea_life.json")
}

/// Grows it all, or takes it from the file where it is kept, because it takes a while.
///
/// # Panics
/// When the data file names something that no builder makes.
#[must_use]
pub fn all() -> Sea {
    const NAME: &str = "island-sea-life-";
    let mut key = file::hash(foreplay_reef::cook_id(), include_bytes!("sea_life.rs"));
    key = file::hash(key, ROLES.as_bytes());
    // the animals have no number of their own for their builders: a small one of each tells
    for f in roles().values().filter_map(|r| bony::called(&r.what)) {
        key = f.grow(bony::Near::Far).vertices.iter().fold(key, |k, v| file::hash(k, bytemuck::cast_slice(&[v.pos.to_array(), v.colour.to_array()])));
    }
    let path = file::folder().map(|d| d.join(format!("{NAME}{key:016x}.bin")));
    if let Some(all) = path.as_deref().and_then(file::read).and_then(|b| unpack(&b)) {
        return all;
    }
    let t = std::time::Instant::now();
    let grown: Vec<(String, Steps, Vec<Perch>)> = roles().into_par_iter().map(|(name, r)| { let (s, on) = grown(&name, &r); (name, s, on) }).collect();
    let mut out = Sea::default();
    for (name, steps, on) in grown {
        if !on.is_empty() {
            out.perches.insert(name.clone(), on);
        }
        out.pieces.insert(name, steps);
    }
    crate::load_log::note(&format!("[sea life] {} grown in {:?}", out.pieces.len(), t.elapsed()));
    if let Some(Err(e)) = path.map(|p| file::write(&p, NAME, &pack(&out))) {
        crate::load_log::note(&format!("[sea life] not kept: {e}"));
    }
    out
}

/// How fast a kind swims in its own time, metres a second.
#[must_use]
pub fn pace(name: &str) -> f32 {
    let what = roles().get(name).unwrap_or_else(|| panic!("no {name} in data/sea_life.json")).what.clone();
    match what.as_str() {
        "hammerhead" => hammerhead::GREAT_HAMMERHEAD.swimmer(Vec3::ZERO, 0.0, 0.0).way.stroke.slow,
        "batray" => batray::BAT_RAY.stroke.slow,
        fish => bony::called(fish).unwrap_or_else(|| panic!("{name} does not swim")).stroke.slow,
    }
}

/// A piece, and what grows on it.
fn grown(name: &str, r: &Role) -> (Steps, Vec<Perch>) {
    let size = |usual: Vec3| r.size.map_or(usual, Vec3::from);
    if let Some(c) = Coral::ALL.into_iter().find(|c| slug(*c) == r.what) {
        let piece = coral(&CoralSpec::new(c, size(c.usual_size()), r.seed)).unwrap_or_else(|e| panic!("{name}: {e}"));
        return (steps(&CORAL, piece.lods.len(), |k| stony(&piece, k, c.sways())), Vec::new());
    }
    let form = match r.what.as_str() {
        "block" => Some(Form::Block),
        "ledge" => Some(Form::Ledge),
        "arch" => Some(Form::Arch),
        "rubble" => Some(Form::Rubble),
        _ => None,
    };
    if let Some(form) = form {
        let piece = reef_rock(&ReefSpec::new(form, size(Vec3::new(2.0, 1.2, 1.8)), r.seed)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut on = Vec::new();
        if form != Form::Rubble {
            // walls fill up with fans and tubes if one lets them
            let kinds = Coral::ALL.map(|c| match c { Coral::SeaFan => 0.3, Coral::TubeSponge => 0.5, _ => 1.0 });
            let spec = SettleSpec { seed: r.seed, thick: 5.0, largest: 0.7, kinds, ..SettleSpec::default() };
            on = settle(&piece, &spec).into_iter().take(PERCHES).map(|s| Perch { coral: Coral::ALL.iter().position(|c| *c == s.coral).expect("one of all") as u32, pick: s.pick, at: s.at.into(), turn: s.turn.into(), scale: s.scale }).collect();
        }
        return (steps(&ROCK, piece.lods.len(), |k| stony(&piece, k, false)), on);
    }
    if let Some(kind) = tide::called(&r.what) {
        let fine = kind.body(0.5);
        let whole = still(&fine);
        let across = extent(&whole).max_element();
        let steps = steps(&SMALL, 3, |k| if k == 0 { whole.clone() } else { thinned(&whole, across / [22.0, 7.0][k - 1], 1) });
        return (steps, Vec::new());
    }
    let steps = match r.what.as_str() {
        "hammerhead" => {
            let body = hammerhead::GREAT_HAMMERHEAD.grow();
            let mut one = hammerhead::GREAT_HAMMERHEAD.swimmer(Vec3::ZERO, 0.0, 0.0);
            let film = Film::new(&body, Vec3::X, |dt| { one.step(dt, AHEAD, false); one.pose() });
            large(&film.play(&body))
        }
        "batray" => {
            let body = batray::BAT_RAY.grow();
            let mut one = batray::BAT_RAY.swimmer(Vec3::ZERO, 0.0, 0.0);
            let film = Film::new(&body, Vec3::Y, |dt| { one.step(dt, AHEAD, false); one.pose() });
            large(&film.play(&body))
        }
        fish => {
            let plan = bony::called(fish).unwrap_or_else(|| panic!("{name}: nobody makes a {fish}"));
            let school = plan.grow(bony::Near::School);
            let mut one = plan.swimmer(Vec3::ZERO, 0.0, 0.0);
            let film = Film::new(&school, Vec3::X, |dt| { one.step(dt, AHEAD, false); one.pose() });
            let far = film.play(&plan.grow(bony::Near::Far));
            let long = extent(&far).z;
            steps(&FISH, 4, |k| match k {
                0 => film.play(&plan.grow(bony::Near::Close)),
                1 => film.play(&school),
                2 => far.clone(),
                _ => thinned(&far, long / 9.0, 0),
            })
        }
    };
    (steps, Vec::new())
}

/// Where the filmed one is going.
const AHEAD: Vec3 = Vec3::new(0.0, 0.0, 1.0e4);

fn slug(c: Coral) -> &'static str {
    match c {
        Coral::Staghorn => "staghorn",
        Coral::Table => "table",
        Coral::Brain => "brain",
        Coral::SeaFan => "sea_fan",
        Coral::Boulder => "boulder",
        Coral::Plate => "plate",
        Coral::Pillar => "pillar",
        Coral::Plume => "plume",
        Coral::TubeSponge => "tube_sponge",
        Coral::BarrelSponge => "barrel_sponge",
    }
}

/// `count` meshes from the places of `from`, and nothing beyond the last place.
fn steps(from: &[f32], count: usize, mesh: impl Fn(usize) -> Mesh) -> Steps {
    let last = from.len() - 1;
    let mut out: Steps = (0..last).map(|k| (from[k], mesh(k.min(count - 1)))).collect();
    out.push((from[last], Mesh::new()));
    out
}

fn large(whole: &Mesh) -> Steps {
    let long = extent(whole).z;
    let thin = usize::from(whole.vertices[0].aux < 0.0);
    steps(&LARGE, 4, |k| if k == 0 { whole.clone() } else { thinned(whole, long / [90.0, 40.0, 16.0][k - 1], thin) })
}

fn extent(m: &Mesh) -> Vec3 {
    let (lo, hi) = m.bounds();
    hi - lo
}

/// A corner of [`mat::REEF`].
fn stony(piece: &Piece, k: usize, sways: bool) -> Mesh {
    let l = &piece.lods[k];
    let vertices = l.vertices.iter().map(|v| Vertex {
        pos: v.pos.into(),
        normal: v.normal.into(),
        uv: v.uv,
        color: [1.0, 1.0, 1.0, piece.kind as f32],
        mat: mat::REEF,
        aux: v.aux,
        wind: if sways { 0.12 * v.uv[0] * v.uv[0] } else { 0.0 },
        ao: v.uv[1].clamp(0.0, 1.0).sqrt() * v.aux.clamp(0.2, 1.0),
    });
    Mesh { vertices: vertices.collect(), indices: l.indices.clone() }
}

/// An animal that keeps its place.
fn still(body: &Body) -> Mesh {
    let vertices = body.vertices.iter().map(|v| Vertex { pos: v.pos.into(), normal: v.normal.into(), ..coat(v) });
    Mesh { vertices: vertices.collect(), indices: body.indices.clone() }
}

fn coat(v: &foreplay_fauna::Vertex) -> Vertex {
    Vertex { color: [v.colour.x, v.colour.y, v.colour.z, v.rough], mat: mat::SWIMMER, ao: 1.0, ..Vertex::default() }
}

/// One beat of an animal under way.
struct Film {
    /// Which way it beats: sideways or up.
    axis: Vec3,
    /// Beats a second.
    rate: f32,
    /// How it is posed at each moment of whole beats, itself kept in place.
    poses: Vec<Pose>,
}

impl Film {
    const DT: f32 = 1.0 / 60.0;

    /// `on` takes it one step further and says how it is posed.
    fn new(body: &Body, axis: Vec3, mut on: impl FnMut(f32) -> Pose) -> Self {
        // it gets going first
        for _ in 0..360 {
            on(Self::DT);
        }
        let mut poses: Vec<Pose> = (0..900).map(|_| on(Self::DT)).collect();
        // its way is taken out: a straight line at one speed
        let n = poses.len() as f32;
        let (from, to) = (mean(&poses[..60]), mean(&poses[poses.len() - 60..]));
        let speed = (to - from) / (n - 60.0);
        for (k, p) in poses.iter_mut().enumerate() {
            let at = from + speed * (k as f32 - 29.5);
            for (_, start) in &mut p.joints {
                *start -= at;
            }
        }
        // the point that goes furthest tells the beat; a stretch without a glide shows it best
        let track = |v: usize| -> Vec<f32> { poses.iter().map(|p| hung(body, v, p).0.dot(axis)).collect() };
        let probe = (0..body.vertices.len()).step_by(body.vertices.len() / 200 + 1).map(track).max_by(|a, b| spread(a).total_cmp(&spread(b))).expect("a body");
        let mut best = (0.0, 1.0, 0, 1);
        for k in 0..190 {
            let rate = 0.18 * 1.02f32.powi(k);
            let long = (2.0 / (rate * Self::DT)).round() as usize;
            if long < 8 || long > probe.len() {
                continue;
            }
            for start in (0..=probe.len() - long).step_by((long / 8).max(1)) {
                let far = harmonic(&probe[start..start + long], rate).length();
                if far > best.0 {
                    best = (far, rate, start, long);
                }
            }
        }
        let (_, rate, start, long) = best;
        poses.drain(..start);
        poses.truncate(long);
        Self { axis, rate, poses }
    }

    /// The body as it is on the mean over a beat, and how each vertex goes round that.
    fn play(&self, body: &Body) -> Mesh {
        let n = self.poses.len() as f32;
        let vertices = (0..body.vertices.len()).map(|k| {
            let (mut pos, mut normal, mut turn) = (Vec3::ZERO, Vec3::ZERO, bevy_math::Vec2::ZERO);
            for (i, pose) in self.poses.iter().enumerate() {
                let (p, q) = hung(body, k, pose);
                pos += p;
                normal += q * body.vertices[k].normal;
                turn += bevy_math::Vec2::from_angle(TAU * self.rate * Self::DT * i as f32) * p.dot(self.axis);
            }
            let sign = if self.axis.y > 0.5 { -1.0 } else { 1.0 };
            Vertex { pos: (pos / n).to_array(), normal: normal.normalize_or(Vec3::Y).to_array(), uv: (turn * 2.0 / n).to_array(), aux: sign * self.rate, ..coat(&body.vertices[k]) }
        });
        Mesh { vertices: vertices.collect(), indices: body.indices.clone() }
    }
}

fn mean(poses: &[Pose]) -> Vec3 {
    poses.iter().map(|p| p.joints[0].1).sum::<Vec3>() / poses.len() as f32
}

fn spread(a: &[f32]) -> f32 {
    a.iter().copied().fold(f32::MIN, f32::max) - a.iter().copied().fold(f32::MAX, f32::min)
}

/// How far it goes as a turning arrow at `rate`.
fn harmonic(a: &[f32], rate: f32) -> bevy_math::Vec2 {
    let mid = a.iter().sum::<f32>() / a.len() as f32;
    a.iter().enumerate().map(|(i, x)| bevy_math::Vec2::from_angle(TAU * rate * Film::DT * i as f32) * (x - mid)).sum::<bevy_math::Vec2>() * 2.0 / a.len() as f32
}

/// Where a vertex is in a pose, and how it is turned.
fn hung(body: &Body, k: usize, pose: &Pose) -> (Vec3, Quat) {
    let v = &body.vertices[k];
    let (mut at, mut turn) = (Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0));
    for (b, w) in v.bones.iter().zip(v.weights) {
        if w > 0.0 {
            let (q, start) = pose.joints[*b as usize];
            at += (start + q * (v.pos - body.rest[*b as usize])) * w;
            turn = turn + q * w * if turn.dot(q) < 0.0 { -1.0 } else { 1.0 };
        }
    }
    (at, turn.normalize())
}

/// Fewer triangles for far off: what lies within a cell of `cell` metres and faces the same way
/// along the axis `thin` becomes one corner.
pub fn thinned(m: &Mesh, cell: f32, thin: usize) -> Mesh {
    let mut of: HashMap<[i32; 4], u32> = HashMap::new();
    let mut out = Mesh::new();
    let mut count: Vec<f32> = Vec::new();
    let to: Vec<u32> = m
        .vertices
        .iter()
        .map(|v| {
            let c = |k: usize| (v.pos[k] / cell).floor() as i32;
            let k = *of.entry([c(0), c(1), c(2), i32::from(v.normal[thin] > 0.0)]).or_insert_with(|| {
                out.vertices.push(Vertex { mat: v.mat, ..Vertex::default() });
                count.push(0.0);
                count.len() as u32 - 1
            });
            let w = &mut out.vertices[k as usize];
            let add = |a: &mut [f32], b: &[f32]| a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            add(&mut w.pos, &v.pos);
            add(&mut w.normal, &v.normal);
            add(&mut w.uv, &v.uv);
            add(&mut w.color, &v.color);
            w.aux += v.aux;
            w.ao += v.ao;
            count[k as usize] += 1.0;
            k
        })
        .collect();
    for (v, n) in out.vertices.iter_mut().zip(&count) {
        let part = |a: &mut [f32]| a.iter_mut().for_each(|a| *a /= n);
        part(&mut v.pos);
        part(&mut v.uv);
        part(&mut v.color);
        v.normal = Vec3::from(v.normal).normalize_or(Vec3::Y).to_array();
        v.aux /= n;
        v.ao /= n;
    }
    let mut seen = std::collections::HashSet::new();
    for t in m.indices.chunks_exact(3) {
        let t = [to[t[0] as usize], to[t[1] as usize], to[t[2] as usize]];
        let mut same = t;
        same.sort_unstable();
        if same[0] != same[1] && same[1] != same[2] && seen.insert(same) {
            out.indices.extend(t);
        }
    }
    out
}

/// For a file: for each step how far, how many vertices and indices, and those; then for each
/// rock how many corals, and those.
fn pack(all: &Sea) -> Vec<u8> {
    let mut out = Vec::new();
    for (far, m) in all.pieces.values().flat_map(|s| s.iter()) {
        out.extend_from_slice(&far.to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&[m.vertices.len() as u32, m.indices.len() as u32]));
        out.extend_from_slice(bytemuck::cast_slice(&m.vertices));
        out.extend_from_slice(bytemuck::cast_slice(&m.indices));
    }
    for name in all.pieces.keys() {
        let on = all.perches.get(name).map_or(&[][..], |p| p);
        out.extend_from_slice(&(on.len() as u32).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(on));
    }
    out
}

/// What [`pack`] wrote; `None` if the file is damaged. A piece ends with its empty step.
fn unpack(b: &[u8]) -> Option<Sea> {
    let mut rest = b;
    let mut take = |n: usize| {
        let (a, b) = rest.split_at_checked(n)?;
        rest = b;
        Some(a)
    };
    let mut out = Sea::default();
    for name in roles().into_keys() {
        let mut steps = Steps::new();
        loop {
            let head = take(12)?;
            let word = |k: usize| u32::from_le_bytes(head[k * 4..k * 4 + 4].try_into().unwrap());
            let (nv, ni) = (word(1) as usize, word(2) as usize);
            let vertices: Vec<Vertex> = bytemuck::pod_collect_to_vec(take(nv.checked_mul(size_of::<Vertex>())?)?);
            let indices: Vec<u32> = bytemuck::pod_collect_to_vec(take(ni.checked_mul(4)?)?);
            if indices.iter().any(|i| *i as usize >= nv) {
                return None;
            }
            steps.push((f32::from_bits(word(0)), Mesh { vertices, indices }));
            if nv == 0 {
                break;
            }
        }
        out.pieces.insert(name, steps);
    }
    for name in roles().into_keys() {
        let n = u32::from_le_bytes(take(4)?.try_into().unwrap()) as usize;
        let on: Vec<Perch> = bytemuck::pod_collect_to_vec(take(n.checked_mul(size_of::<Perch>())?)?);
        if on.iter().any(|p| p.coral as usize >= Coral::ALL.len()) {
            return None;
        }
        if n > 0 {
            out.perches.insert(name, on);
        }
    }
    rest.is_empty().then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sea_life_is_whole_swims_and_comes_back_from_its_file() {
        let all = all();
        for (name, s) in &all.pieces {
            let tris: Vec<usize> = s.iter().map(|s| s.1.triangle_count()).collect();
            let v = &s[0].1.vertices;
            let far = v.iter().map(|v| v.uv[0].hypot(v.uv[1])).fold(0.0, f32::max);
            let size = extent(&s[0].1);
            eprintln!("{name:20} {size:.2} {tris:?} rate {:.2} far {far:.3}", v[0].aux);
            assert!(tris.windows(2).all(|w| w[1] < w[0]) && tris[s.len() - 1] == 0, "{name}: {tris:?}");
            assert!(tris[s.len() - 2] <= 1_200, "{name}: {tris:?}");
            assert!(s.iter().flat_map(|s| &s.1.vertices).all(|v| Vec3::from(v.pos).is_finite() && Vec3::from(v.normal).is_finite() && v.uv[0].is_finite()), "{name}");
            if name.starts_with("fish") || name.starts_with("shark") {
                assert!(size.z > 1.4 * size.x, "{name} lies along z: {size}");
                assert!((0.02..0.2).contains(&(far / size.z)) || roles()[name].what != "sardine", "{name} beats {far} m");
                assert!((0.2..9.0).contains(&v[0].aux), "{name}: {} beats", v[0].aux);
            }
            if name.starts_with("ray") {
                assert!(v[0].aux < 0.0 && far / size.x > 0.05, "{name}: {} beats of {far} m", v[0].aux);
            }
        }
        for (name, on) in &all.perches {
            eprintln!("{name}: {} corals", on.len());
            assert!(on.iter().all(|p| !corals(p.coral).is_empty()), "{name}");
        }
        assert!(all.perches["reef_rock_a"].len() >= 8 && all.perches["reef_rock_b"].len() >= 8);
        let bytes = pack(&all);
        assert_eq!(pack(&unpack(&bytes).expect("the same")), bytes);
        assert!(unpack(&bytes[..bytes.len() - 4]).is_none());
    }
}
