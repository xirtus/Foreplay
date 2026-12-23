// SPDX-License-Identifier: MPL-2.0
//! The caravan camp from Polymour and people from Persona, as shapes for the desert renderer, and
//! the camp as an obstacle for the drifting sand.

use bevy_math::{DVec3, Vec3};
use foreplay_people::Motion;
use foreplay_persona::face_cast::{cast_member, cast_person};
use foreplay_persona::robe::{Worn, Dress, Sheet, dress, under_robe};
use foreplay_polyamour::building_model::{BuildingModel, Stuff};
use foreplay_polyamour::caravan_tent::{CampSpec, camp_on};
use foreplay_polyamour::dromedary::{Camel, CamelSpec, Part, camel, rope};
use foreplay_sand::dunes::Dunes;
use foreplay_sand::dunes::render::{ThingVertex, Things, kind};

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn kind_of(s: Stuff) -> f32 {
    match s {
        Stuff::Cloth => kind::CLOTH,
        Stuff::Rope => kind::ROPE,
        Stuff::Bark | Stuff::Timber | Stuff::PaintedWood => kind::WOOD,
        Stuff::Sandstone | Stuff::Limestone | Stuff::Granite => kind::STONE,
        Stuff::Bronze | Stuff::Gilt => kind::BRASS,
        Stuff::Terracotta | Stuff::Brick | Stuff::Adobe => kind::CLAY,
        _ => kind::DARK,
    }
}

/// The camp turned so that its closed backs face a wind along +X, standing on `ground`.
pub fn camp(ground: &dyn Fn(f32, f32) -> f32) -> Res<Things> {
    // the camp's own +Z (its open side) lies along the world's +X
    let turn = |p: Vec3| Vec3::new(p.z, p.y, -p.x);
    let model = camp_on(&CampSpec::default(), &|x, z| f64::from(ground(z as f32, -x as f32)))?;
    let mut t = add_model(&model);
    for v in &mut t.vertices {
        v.pos = turn(v.pos.into()).to_array();
        v.normal = turn(v.normal.into()).to_array();
    }
    hang(&mut t);
    Ok(t)
}

fn add_model(m: &BuildingModel) -> Things {
    let mut t = Things::default();
    for p in &m.pieces {
        let s = &m.shapes[p.shape as usize];
        let Some(l) = s.lods.first() else { continue };
        let base = t.vertices.len() as u32;
        let row = |r: usize, v: [f32; 3], w: f32| p.m[r][0] * v[0] + p.m[r][1] * v[1] + p.m[r][2] * v[2] + p.m[r][3] * w;
        let kind = [kind_of(s.stuff), if s.stuff == Stuff::Cloth && p.tint >= 100.0 { 5.0 } else { p.tint }, (p.seed % 1021) as f32 / 1021.0, 0.0];
        for v in &l.mesh.vertices {
            let n = Vec3::new(row(0, v.normal, 0.0), row(1, v.normal, 0.0), row(2, v.normal, 0.0)).normalize_or(Vec3::Y);
            t.vertices.push(ThingVertex { pos: std::array::from_fn(|r| row(r, v.pos, 1.0)), normal: n.to_array(), uv: v.uv, color: [0.5, 0.4, 0.3, 0.0], kind });
        }
        t.indices.extend(l.mesh.indices.iter().map(|i| i + base));
    }
    t
}

/// How freely each bit of tent cloth can move: not at all at a pole or a rope, most in between.
fn hang(t: &mut Things) {
    let cell = 0.5f32;
    let key = |p: [f32; 3]| [0, 1, 2].map(|k: usize| (p[k] / cell).floor() as i32);
    let mut held: std::collections::HashMap<[i32; 3], Vec<Vec3>> = Default::default();
    for v in t.vertices.iter().filter(|v| v.kind[0] == kind::ROPE || v.kind[0] == kind::WOOD).step_by(5) {
        held.entry(key(v.pos)).or_default().push(v.pos.into());
    }
    for v in &mut t.vertices {
        // roof and walls (3) and the bands sewn on them (4); rugs and cushions stay put
        if v.kind[0] != kind::CLOTH || !(v.kind[1] == 3.0 || v.kind[1] == 4.0) {
            continue;
        }
        let (k, p) = (key(v.pos), Vec3::from(v.pos));
        let mut near = 1.5f32;
        for dx in -3..=3 {
            for dy in -3..=3 {
                for dz in -3..=3 {
                    for q in held.get(&[k[0] + dx, k[1] + dy, k[2] + dz]).into_iter().flatten() {
                        near = near.min(p.distance(*q));
                    }
                }
            }
        }
        v.color[3] = ((near - 0.06) / 1.3).clamp(0.0, 1.0).powf(1.3);
    }
}

/// Someone in the camp: who, where (x, z), which way they look, and the colour of cloak and scarf.
pub struct Traveller {
    pub name: &'static str,
    pub at: [f32; 2],
    pub yaw: f32,
    pub cloak: [f32; 3],
    pub scarf: [f32; 3],
    pub motion: Motion,
    /// Wind along +X, m/s.
    pub wind: f32,
}

/// People of the cast in cloaks and head scarves, dressed for the desert. The wind (along +X)
/// plays with what hangs free.
pub fn people(t: &mut Things, ground: &dyn Fn(f32, f32) -> f32, who: &[Traveller]) -> Res<()> {
    for (k, w) in who.iter().enumerate() {
        let p = cast_person(cast_member(w.name).ok_or("no such person")?)?;
        let mut pose = w.motion.pose(&p.anatomy, w.motion.period() * k as f32 / 6.0);
        pose.rotate("cervical_5", [1.0, 0.0, 0.0], 10.0);
        let mut skin = p.pose(&pose)?;
        let low = skin.iter().map(|v| v[1]).fold(f32::MAX, f32::min);
        skin.iter_mut().for_each(|v| v[1] -= low);
        let mesh = p.mesh(&skin);
        let mut own = Things::default();
        let body: Vec<Vec3> = mesh.positions.iter().map(|&p| p.into()).collect();
        let tall = body.iter().map(|p| p.y).fold(0.0, f32::max);
        let normals: Vec<Vec3> = mesh.normals.iter().map(|&n| n.into()).collect();
        let (s, c) = w.yaw.sin_cos();
        // the world's +X, where the wind goes, in their own axes
        let d = dress(&body, &normals, &Dress { wind: Vec3::new(c, 0.0, s) * w.wind, ..Default::default() });
        let mut shows = Vec::with_capacity(body.len());
        for ((p, n), c) in body.iter().zip(&normals).zip(&mesh.colors) {
            let seen = under_robe(*p, *n, [c[0], c[1], c[2]], tall);
            shows.push(seen.is_some());
            let (p, c) = seen.unwrap_or((*p, [0.0; 3]));
            own.vertices.push(ThingVertex { pos: p.to_array(), normal: n.to_array(), uv: [0.0; 2], color: [c[0], c[1], c[2], 0.0], kind: [kind::PERSON, 0.0, 0.0, 0.0] });
        }
        own.indices.extend(mesh.indices.chunks_exact(3).filter(|f| f.iter().all(|&i| shows[i as usize])).flatten());
        let seed = 0.13 + k as f32 * 0.17;
        cloth(&mut own, &d.cloak, w.cloak, seed);
        cloth(&mut own, &d.head, w.scarf, seed + 0.4);
        cord(&mut own, &d.cord);
        let turn = |v: [f32; 3]| [c * v[0] + s * v[2], v[1], c * v[2] - s * v[0]];
        let base = t.vertices.len() as u32;
        let h = ground(w.at[0], w.at[1]) - 0.03;
        for v in &own.vertices {
            let q = turn(v.pos);
            t.vertices.push(ThingVertex { pos: [q[0] + w.at[0], q[1] + h, q[2] + w.at[1]], normal: turn(v.normal), ..*v });
        }
        t.indices.extend(own.indices.iter().map(|i| i + base));
    }
    Ok(())
}

/// Someone who moves, in clothes that move with them.
pub struct Walker {
    person: foreplay_people::Person,
    worn: Worn,
    cloak: [f32; 3],
    scarf: [f32; 3],
    tall: f32,
}

/// Where a walker is in one picture.
#[derive(Clone, Copy, Debug)]
pub struct Moment {
    /// Seconds into the walk, and how much of it shows: 0 stands still.
    pub beat: f32,
    pub yaw: f32,
    pub feet: Vec3,
    /// How deep they stand, metres.
    pub down: f32,
    /// Wind they feel, along the world's axes, m/s, and seconds since the last picture.
    pub wind: Vec3,
    pub dt: f32,
}

fn posed(p: &foreplay_people::Person, beat: f32) -> Res<foreplay_people::PersonMesh> {
    let mut pose = Motion::Walk.pose(&p.anatomy, beat);
    pose.rotate("cervical_5", [1.0, 0.0, 0.0], 10.0);
    let mut skin = p.pose(&pose)?;
    let low = skin.iter().map(|v| v[1]).fold(f32::MAX, f32::min);
    skin.iter_mut().for_each(|v| v[1] -= low);
    Ok(p.mesh(&skin))
}

fn points(a: &[[f32; 3]]) -> Vec<Vec3> {
    a.iter().map(|&p| p.into()).collect()
}

impl Walker {
    pub fn new(name: &str, cloak: [f32; 3], scarf: [f32; 3]) -> Res<Self> {
        let person = cast_person(cast_member(name).ok_or("no such person")?)?;
        let mesh = posed(&person, 0.0)?;
        let body = points(&mesh.positions);
        let tall = body.iter().map(|p| p.y).fold(0.0, f32::max);
        let worn = Worn::new(&body, &points(&mesh.normals), &Dress::default());
        Ok(Self { person, worn, cloak, scarf, tall })
    }

    pub fn show(&mut self, t: &mut Things, m: &Moment) -> Res<()> {
        let mesh = posed(&self.person, m.beat)?;
        let body = points(&mesh.positions);
        let (s, c) = m.yaw.sin_cos();
        let own_wind = Vec3::new(c * m.wind.x - s * m.wind.z, m.wind.y, s * m.wind.x + c * m.wind.z);
        let d = self.worn.go_on(&body, &points(&mesh.normals), own_wind, m.down, m.dt);
        let mut own = Things::default();
        let mut shows = Vec::with_capacity(body.len());
        for ((p, n), c) in body.iter().zip(&mesh.normals).zip(&mesh.colors) {
            let seen = under_robe(*p, Vec3::from(*n), [c[0], c[1], c[2]], self.tall);
            shows.push(seen.is_some());
            let (p, c) = seen.unwrap_or((*p, [0.0; 3]));
            own.vertices.push(ThingVertex { pos: p.to_array(), normal: *n, uv: [0.0; 2], color: [c[0], c[1], c[2], 0.0], kind: [kind::PERSON, 0.0, 0.0, 0.0] });
        }
        own.indices.extend(mesh.indices.chunks_exact(3).filter(|f| f.iter().all(|&i| shows[i as usize])).flatten());
        cloth(&mut own, &d.cloak, self.cloak, 0.13);
        cloth(&mut own, &d.head, self.scarf, 0.53);
        cord(&mut own, &d.cord);
        let turn = |v: [f32; 3]| [c * v[0] + s * v[2], v[1], c * v[2] - s * v[0]];
        let base = t.vertices.len() as u32;
        let at = m.feet - Vec3::Y * m.down;
        t.vertices.extend(own.vertices.iter().map(|v| ThingVertex { pos: (Vec3::from(turn(v.pos)) + at).to_array(), normal: turn(v.normal), ..*v }));
        t.indices.extend(own.indices.iter().map(|i| i + base));
        Ok(())
    }
}

/// Camels one behind the other on a path, tied nose to tail, with someone on foot in front.
pub fn caravan(t: &mut Things, ground: &dyn Fn(f32, f32) -> f32, path: &[[f32; 2]], camels: usize) -> Res<()> {
    let mut run = vec![0.0f32];
    for w in path.windows(2) {
        run.push(run[run.len() - 1] + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
    }
    let long = run[run.len() - 1];
    let at = |s: f32| {
        let k = run.partition_point(|r| *r < s).clamp(1, run.len() - 1);
        let f = (s - run[k - 1]) / (run[k] - run[k - 1]).max(1e-3);
        [0, 1].map(|i| path[k - 1][i] + (path[k][i] - path[k - 1][i]) * f)
    };
    let place = |s: f32, half: f32| {
        let (a, b) = (at(s - half), at(s + half));
        let (ha, hb) = (ground(a[0], a[1]), ground(b[0], b[1]));
        let d = Vec3::new(b[0] - a[0], hb - ha, b[1] - a[1]);
        // the body leans with the slope, less than the ground does
        let ahead = Vec3::new(d.x, d.y * 0.8, d.z).normalize();
        let side = Vec3::Y.cross(ahead).normalize();
        (Vec3::new((a[0] + b[0]) * 0.5, (ha + hb) * 0.5, (a[1] + b[1]) * 0.5), side, ahead.cross(side), ahead)
    };
    let front = long - 1.0;
    let lead = at(front);
    let (from, _, _, ahead) = place(front, 0.5);
    people(t, ground, &[Traveller { name: "Kwame", at: lead, yaw: ahead.x.atan2(ahead.z), cloak: [0.60, 0.55, 0.46], scarf: [0.42, 0.035, 0.03], motion: Motion::Walk, wind: 3.0 }])?;
    let mut tie = from + Vec3::Y * 1.0;
    for k in 0..camels {
        let c = camel(&CamelSpec { stride: k as f32 * 0.37 + 0.12, walking: 1.0, loaded: true, seed: k as u32 + 3, ..Default::default() });
        let (o, x, y, z) = place(front - 3.0 - 4.1 * k as f32, 0.62);
        let turn = |p: Vec3| x * p.x + y * p.y + z * p.z;
        add_camel(t, &c, &|p| o + turn(p) - Vec3::Y * 0.02, &turn, k as f32 * 0.21 + 0.1);
        // the lead rope hangs through
        let (a, b) = (tie, o + turn(c.chin));
        let mut r = Camel::default();
        let line: Vec<Vec3> = (0..=24).map(|i| { let f = i as f32 / 24.0; a.lerp(b, f) - Vec3::Y * 0.9 * f * (1.0 - f) }).collect();
        rope(&mut r, &line, 0.009);
        add_camel(t, &r, &|p| p, &|p| p, 0.0);
        tie = o + turn(c.back);
    }
    Ok(())
}

fn add_camel(t: &mut Things, c: &Camel, place: &dyn Fn(Vec3) -> Vec3, turn: &dyn Fn(Vec3) -> Vec3, seed: f32) {
    let base = t.vertices.len() as u32;
    for i in 0..c.points.len() {
        let (kind, tint) = match c.parts[i] {
            Part::Fur => (kind::FUR, 0.0),
            Part::Eye => (kind::PERSON, 0.0),
            Part::Woven => (kind::CLOTH, 5.0),
            Part::Rope => (kind::ROPE, 0.0),
            Part::Wood => (kind::WOOD, 0.0),
        };
        let q = c.colors[i];
        t.vertices.push(ThingVertex { pos: place(c.points[i]).to_array(), normal: turn(c.normals[i]).to_array(), uv: c.uv[i], color: [q[0], q[1], q[2], 0.0], kind: [kind, tint, seed, 0.0] });
    }
    t.indices.extend(c.triangles.iter().flatten().map(|i| i + base));
}

fn cloth(t: &mut Things, s: &Sheet, color: [f32; 3], seed: f32) {
    let base = t.vertices.len() as u32;
    for (((p, n), uv), free) in s.points.iter().zip(&s.normals).zip(&s.uv).zip(&s.free) {
        t.vertices.push(ThingVertex { pos: p.to_array(), normal: n.to_array(), uv: *uv, color: [color[0], color[1], color[2], free * 0.35], kind: [kind::CLOTH, 8.0, seed, 0.0] });
    }
    t.indices.extend(s.triangles.iter().flatten().map(|i| i + base));
}

/// The black cord that holds a head cloth, wound twice.
fn cord(t: &mut Things, line: &[Vec3]) {
    let (n, m) = (line.len(), 8);
    let mid = line.iter().copied().sum::<Vec3>() / n as f32;
    for up in [-0.0065f32, 0.0065] {
        let base = t.vertices.len() as u32;
        for p in line {
            let out = (*p - mid).with_y(0.0).normalize_or(Vec3::X);
            for k in 0..m {
                let (s, c) = (k as f32 / m as f32 * std::f32::consts::TAU).sin_cos();
                let e = out * c + Vec3::Y * s;
                t.vertices.push(ThingVertex { pos: (*p + out * 0.006 + Vec3::Y * up + e * 0.0068).to_array(), normal: e.to_array(), uv: [0.0; 2], color: [0.02, 0.02, 0.02, 0.0], kind: [kind::DARK, 0.0, 0.0, 0.0] });
            }
        }
        for j in 0..n {
            for k in 0..m {
                let i = |j: usize, k: usize| base + ((j % n) * m + k % m) as u32;
                t.indices.extend([i(j, k), i(j + 1, k), i(j, k + 1), i(j, k + 1), i(j + 1, k), i(j + 1, k + 1)]);
            }
        }
    }
}

/// The camp as the wind meets it: heights above the ground on a square of `n` cells round the origin.
pub fn block(t: &Things, ground: &dyn Fn(f32, f32) -> f32, n: usize, cell: f32) -> Vec<f32> {
    let mut rock = vec![0.0f32; n * n];
    let mid = n as f32 * 0.5;
    for f in t.indices.chunks_exact(3) {
        let v = [0, 1, 2].map(|k| &t.vertices[f[k] as usize]);
        if v[0].kind[0] == kind::ROPE || v[0].kind[0] == kind::WOOD || v[0].kind[0] == kind::PERSON || v[0].kind[0] == kind::FUR {
            continue;
        }
        let p = v.map(|v| DVec3::from(v.pos.map(f64::from)));
        let far = (p[0].distance(p[1]).max(p[0].distance(p[2])) / f64::from(cell) * 1.5).ceil().max(1.0) as usize;
        for i in 0..=far {
            for j in 0..=far - i {
                let (a, b) = (i as f64 / far as f64, j as f64 / far as f64);
                let q = p[0] + (p[1] - p[0]) * a + (p[2] - p[0]) * b;
                let (x, z) = ((q.x as f32 / cell + mid) as i64, (q.z as f32 / cell + mid) as i64);
                if x >= 0 && z >= 0 && x < n as i64 && z < n as i64 {
                    let h = q.y as f32 - ground(q.x as f32, q.z as f32);
                    let r = &mut rock[z as usize * n + x as usize];
                    *r = r.max(h);
                }
            }
        }
    }
    // a hand's height of rug stops no sand
    rock.iter_mut().for_each(|h| if *h < 0.2 { *h = 0.0 });
    // close the pinholes between the triangles: grow by two cells, then shrink again
    for grow in [true, true, false, false] {
        let old = rock.clone();
        for z in 1..n - 1 {
            for x in 1..n - 1 {
                let i = z * n + x;
                let around = [i, i - 1, i + 1, i - n, i + n].map(|k| old[k]);
                rock[i] = if grow { around.into_iter().fold(0.0, f32::max) } else { around.into_iter().fold(f32::MAX, f32::min) };
            }
        }
    }
    rock
}

/// The sand to draw: what lies against the tents runs in under the cloth at its own steepness.
pub fn outside(d: &Dunes, level: f32) -> Dunes {
    let mut o = d.clone();
    let (n, step) = (d.side(), 0.66 * d.cell());
    let under: Vec<bool> = d.rock.iter().map(|r| *r > 0.2).collect();
    o.sand.iter_mut().zip(&under).for_each(|(s, u)| if *u { *s = level });
    let at = |x: usize, z: usize| z * n + x;
    // first in under the cloth, then nothing anywhere steeper than sand can stand
    for (back, rise) in [(false, true), (true, true), (false, true), (true, false), (false, false), (true, false)] {
        for a in 1..(n - 1) * (n - 1) {
            let k = if back { (n - 1) * (n - 1) - a } else { a };
            let (x, z) = (1 + (k - 1) % (n - 2), 1 + (k - 1) / (n - 2));
            if z < n - 1 && (under[at(x, z)] || !rise) {
                let near = [(at(x - 1, z), 1.0), (at(x + 1, z), 1.0), (at(x, z - 1), 1.0), (at(x, z + 1), 1.0), (at(x - 1, z - 1), 1.41), (at(x + 1, z + 1), 1.41), (at(x + 1, z - 1), 1.41), (at(x - 1, z + 1), 1.41)];
                let here = o.sand[at(x, z)];
                o.sand[at(x, z)] = if rise { near.iter().map(|(i, w)| o.sand[*i] - step * w).fold(here, f32::max) } else { near.iter().map(|(i, w)| o.sand[*i] + step * w).fold(here, f32::min) };
            }
        }
    }
    o
}
