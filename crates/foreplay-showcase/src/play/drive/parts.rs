//! The cars made of all their real parts (`foreplay-crumple`): getting them ready, parking them,
//! and drawing them as they stand, bent or whole.
//!
//! Working a car out takes some ten seconds, so that is done once, beside the game, and kept in a
//! file; the cars appear on the shoulder of the coast road as they get ready.

use super::{Garage, spot_on};
use crate::layout::{Layout, RoadKind};
use crate::mesh::{Mesh, Vertex, mat};
use crate::play::{Texture, TexturedDraw};
use bevy_math::{Mat4, Quat, Vec3};
use foreplay_crumple::kit::{Finish, Trim};
use foreplay_crumple::live::{Pattern, Scrap, Skin};
use foreplay_crumple::{CARS, live};
use foreplay_gameplay::vehicle::shell::Shell;
use foreplay_gameplay::{Vehicle, WorldQuery};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, LazyLock};

const NAME: &str = "car-";

/// `FP_CACHE_DIR` names another folder; none is used without a home.
fn folder() -> Option<PathBuf> {
    let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("FP_CACHE_DIR").or_else(|| {
        let own = if cfg!(target_os = "macos") {
            var("HOME").map(|h| h.join("Library/Caches"))
        } else if cfg!(windows) {
            var("LOCALAPPDATA")
        } else {
            var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
        };
        own.map(|d| d.join("foreplay"))
    })
}

/// Write beside the file and move it into place, so that nobody reads half a car.
fn keep(dir: &Path, name: &str, file: &Path, p: &Pattern) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let part = file.with_extension(format!("part{}", std::process::id()));
    std::fs::write(&part, p.to_bytes())?;
    std::fs::rename(&part, file)?;
    // the ones made by older code
    let own = format!("{NAME}{name}-");
    for e in std::fs::read_dir(dir)?.flatten() {
        if e.path() != file && e.path().extension().is_some_and(|x| x == "bin") && e.file_name().to_string_lossy().starts_with(&own) {
            std::fs::remove_file(e.path())?;
        }
    }
    Ok(())
}

/// Read a car from its file, or work it out and write the file.
fn ready(k: usize) -> Pattern {
    let car = &CARS[k];
    let dir = folder();
    let file = dir.as_ref().map(|d| d.join(format!("{NAME}{}-{:016x}.bin", car.name, live::key())));
    if let Some(p) = file.as_ref().and_then(|f| std::fs::read(f).ok()).and_then(|b| Pattern::from_bytes(&b)) {
        return p;
    }
    let p = Pattern::new(car);
    if let (Some(d), Some(f)) = (&dir, &file)
        && let Err(e) = keep(d, car.name, f, &p)
    {
        eprintln!("parts: {} not kept in {}: {e}", car.name, f.display());
    }
    p
}

/// Cars on their way, and where to put them.
#[derive(Debug)]
pub struct Coming {
    from: Receiver<Pattern>,
    spots: Vec<(Vec3, f32)>,
}

/// Start getting the cars ready beside the game.
fn order(spots: Vec<(Vec3, f32)>) -> std::io::Result<Coming> {
    let (to, from) = std::sync::mpsc::channel();
    std::thread::Builder::new().name("parts".into()).spawn(move || {
        let work = || {
            for k in 0..CARS.len() {
                if to.send(ready(k)).is_err() {
                    return;
                }
            }
        };
        // leave the other cores to the game
        match rayon::ThreadPoolBuilder::new().num_threads(2).build() {
            Ok(pool) => pool.install(work),
            Err(_) => work(),
        }
    })?;
    Ok(Coming { from, spots })
}

/// Free places on the shoulder of the coast road, the first near the harbour.
fn spots(lay: &Layout, world: &dyn WorldQuery, cars: &[Vehicle]) -> Vec<(Vec3, f32)> {
    let Some(ring) = lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt)).max_by_key(|r| r.pts.len()) else { return vec![] };
    let n = ring.pts.len();
    let near = ring.pts.iter().enumerate().min_by(|a, b| a.1.distance(lay.harbor.plaza).total_cmp(&b.1.distance(lay.harbor.plaza))).map_or(0, |(k, _)| k);
    let mut out: Vec<(Vec3, f32)> = vec![];
    for k in 0..n {
        let (p, yaw) = spot_on(&ring.pts, near + k, 5.0);
        let free = !world.blocked(Vec3::new(p.x, world.height(p.x, p.z), p.z), 1.6);
        if free && cars.iter().map(|c| c.pos).chain(out.iter().map(|o| o.0)).all(|q| q.distance(p) > 9.0) {
            out.push((p, yaw));
            if out.len() == CARS.len() {
                break;
            }
        }
    }
    out
}

impl Garage {
    /// Have the cars made of parts brought to the island as they get ready.
    pub fn order_parts_cars(&mut self, lay: &Layout, world: &dyn WorldQuery) {
        match order(spots(lay, world, &self.cars)) {
            Ok(c) => self.coming = Some(c),
            Err(e) => eprintln!("parts: no thread to work the cars out on: {e}"),
        }
    }

    /// Only the cars made of parts, waited for.
    #[must_use]
    pub fn parts_cars(lay: &Layout, world: &dyn WorldQuery) -> Self {
        let mut g = Self::new();
        for (k, (at, yaw)) in spots(lay, world, &[]).into_iter().enumerate() {
            g.push(Vehicle::from_parts(Arc::new(ready(k)), at, yaw, world), [1.0; 4]);
        }
        g
    }

    /// Park what has arrived.
    pub(super) fn receive(&mut self, world: &dyn WorldQuery) {
        let Some(c) = &mut self.coming else { return };
        match c.from.try_recv() {
            Ok(p) => {
                let clear = |at: Vec3| self.cars.iter().all(|c| c.pos.distance(at) > 6.0);
                // not on top of someone who has stopped there meanwhile
                if let Some(k) = c.spots.iter().position(|s| clear(s.0)) {
                    let (at, yaw) = c.spots.remove(k);
                    self.push(Vehicle::from_parts(Arc::new(p), at, yaw, world), [1.0; 4]);
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.coming = None,
        }
    }
}

/// How a finish is drawn.
struct Paint {
    color: [f32; 4],
    metal: f32,
    rough: f32,
    mat: u32,
    /// Light that reaches it: what sits under the skin of the car lies in the dark.
    open: f32,
}

fn paint(f: Finish, trim: &Trim) -> Paint {
    let m = |c: [f32; 3], metal: f32, rough: f32, open: f32| Paint { color: [c[0], c[1], c[2], 1.0], metal, rough, mat: mat::METAL, open };
    let lacquer = |c: [f32; 3], metal: f32| Paint { mat: mat::GLOSS_PAINT, ..m(c, metal, 0.42, 1.0) };
    let clear = |c: [f32; 3], a: f32| Paint { color: [c[0], c[1], c[2], a], mat: mat::GLASS_CLEAR, ..m(c, 0.0, 0.06, 1.0) };
    match f {
        Finish::Paint => lacquer(trim.paint, trim.metal * 0.6),
        Finish::Second => lacquer(trim.second, 0.0),
        Finish::Under => m([0.03; 3], 0.0, 0.7, 0.4),
        Finish::Chrome | Finish::Mirror => m([0.80, 0.81, 0.83], 1.0, 0.08, 1.0),
        Finish::Steel | Finish::Tube => m([0.40, 0.40, 0.41], 1.0, 0.45, 0.45),
        Finish::Iron => m([0.10; 3], 0.5, 0.65, 0.4),
        Finish::Silver => m([0.46, 0.46, 0.47], 0.55, 0.45, 0.9),
        Finish::Alloy => m([0.70, 0.70, 0.71], 1.0, 0.32, 0.6),
        Finish::Glass | Finish::Pane => clear([0.02, 0.03, 0.028], 0.22),
        Finish::LampGlass => clear([0.5, 0.52, 0.53], 0.10),
        Finish::RedLens => clear([0.42, 0.008, 0.006], 0.80),
        Finish::AmberLens => clear([0.60, 0.17, 0.01], 0.75),
        Finish::Tape => Paint { mat: mat::GLOSS_PAINT, ..m([0.23, 0.008, 0.015], 0.0, 0.3, 1.0) },
        Finish::Red => Paint { mat: mat::GLOSS_PAINT, ..m([0.42, 0.01, 0.01], 0.0, 0.2, 1.0) },
        Finish::Amber => Paint { mat: mat::GLOSS_PAINT, ..m([0.60, 0.17, 0.01], 0.0, 0.2, 1.0) },
        Finish::Tyre => m([0.026, 0.025, 0.024], 0.0, 0.92, 0.9),
        Finish::White => m([0.58, 0.57, 0.54], 0.0, 0.75, 1.0),
        Finish::Rubber | Finish::Black => m([0.016; 3], 0.0, 0.65, 0.8),
        Finish::Leather => m(trim.seats, 0.0, 0.55, 0.5),
        Finish::Carpet => m(trim.carpet, 0.0, 1.0, 0.35),
        Finish::Wood => Paint { mat: mat::GLOSS_PAINT, ..m([0.24, 0.10, 0.03], 0.0, 0.4, 0.6) },
        Finish::Cloth => m([0.03, 0.03, 0.032], 0.0, 0.95, 0.5),
        Finish::Lining => m([0.40, 0.38, 0.34], 0.0, 0.95, 0.4),
        Finish::Dial => m([0.02; 3], 0.0, 0.3, 0.5),
    }
}

fn see_through(f: Finish) -> bool {
    matches!(f, Finish::Glass | Finish::Pane | Finish::LampGlass | Finish::RedLens | Finish::AmberLens)
}

/// What can be drawn in one go: everything solid, and everything one can see through.
#[derive(Clone, Default)]
struct Pair {
    solid: Option<Arc<Mesh>>,
    clear: Option<Arc<Mesh>>,
}

/// Points and triangles of some parts of a skin.
type Share = (u32, std::ops::Range<u32>, std::ops::Range<u32>);

impl Pair {
    fn new(pat: &Pattern, shares: impl Iterator<Item = Share>, points: &[Vec3], normals: &[Vec3], tris: &[[u32; 3]], off: Vec3) -> Self {
        let mut m = [Mesh::default(), Mesh::default()];
        for (part, p, t) in shares {
            let f = pat.parts[part as usize].finish;
            let look = paint(f, &pat.trim);
            let m = &mut m[usize::from(see_through(f))];
            let to = m.vertices.len() as u32;
            let r = p.start as usize..p.end as usize;
            m.vertices.extend(points[r.clone()].iter().zip(&normals[r]).map(|(x, n)| Vertex {
                pos: (*x - off).to_array(),
                normal: n.to_array(),
                uv: [0.0; 2],
                color: look.color,
                mat: look.mat,
                aux: look.metal,
                wind: look.rough,
                ao: look.open,
            }));
            m.indices.extend(tris[t.start as usize..t.end as usize].iter().flatten().map(|i| i - p.start + to));
        }
        let [solid, clear] = m.map(|m| (!m.indices.is_empty()).then(|| Arc::new(m)));
        Self { solid, clear }
    }

    fn draw(&self, model: Mat4, out: &mut Vec<TexturedDraw>) {
        for (mesh, blend) in [(&self.solid, false), (&self.clear, true)] {
            if let Some(mesh) = mesh {
                out.push(TexturedDraw { mesh: mesh.clone(), model, albedo: PLAIN.clone(), normal: None, metal_rough: None, blend, wet: 0.0 });
            }
        }
    }
}

/// The colours are in the vertices.
static PLAIN: LazyLock<Texture> = LazyLock::new(|| Arc::new(image::RgbaImage::from_pixel(1, 1, image::Rgba([255; 4]))));

/// The meshes of one car, made anew only when its shape has changed.
#[derive(Default)]
pub struct PartsSkin {
    revision: Option<u32>,
    body: Pair,
    wheels: [Pair; 4],
    scraps: Vec<(Arc<Scrap>, Pair)>,
    under: Option<Arc<Mesh>>,
}

/// The dark under a car: a soft patch in the frame of its footprint, one metre to a side.
fn shade() -> Mesh {
    const N: usize = 12;
    let mut m = Mesh::default();
    for i in 0..=N {
        for k in 0..=N {
            let at = |j: usize| 2.0 * j as f32 / N as f32 - 1.0;
            let (x, z) = (at(k), at(i));
            // full in the middle, gone at the rim
            let edge = |a: f32| 1.0 - ((a.abs() - 0.55) / 0.45).clamp(0.0, 1.0);
            let dark = edge(x) * edge(z);
            m.vertices.push(Vertex { pos: [x, 0.0, z], normal: [0.0, 1.0, 0.0], uv: [0.0; 2], color: [0.0, 0.0, 0.0, 0.85 * dark * dark * (3.0 - 2.0 * dark)], mat: mat::METAL, aux: 0.0, wind: 1.0, ao: 0.0 });
            if i < N && k < N {
                let a = (i * (N + 1) + k) as u32;
                let b = a + N as u32 + 1;
                m.indices.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }
    m
}

impl PartsSkin {
    /// Add what is to be drawn of `car`.
    pub fn draws(&mut self, car: &Vehicle, shell: &Shell, out: &mut Vec<TexturedDraw>) {
        let pat = shell.pattern();
        let (pos, rot) = (car.pos, car.rot);
        let share = |k: usize| (k as u32, pat.parts[k].points.clone(), pat.parts[k].tris.clone());
        if self.revision.is_none() {
            let s: &Skin = &pat.skin;
            self.wheels = std::array::from_fn(|w| Pair::new(pat, (0..pat.parts.len()).filter(|&k| pat.parts[k].wheel == Some(w as u8)).map(share), &s.points, &s.normals, &s.tris, pat.hubs[w]));
        }
        // while metal folds the mesh is in the frame of this very moment
        if self.revision != Some(shell.revision()) || shell.crashing() {
            self.revision = Some(shell.revision());
            let (points, normals) = shell.skin(pos, rot);
            let own = (0..pat.parts.len()).filter(|&k| pat.parts[k].wheel.is_none() && shell.wreck().drawn(k)).map(share);
            self.body = Pair::new(pat, own, &points, &normals, &pat.skin.tris, Vec3::ZERO);
        }
        let frame = Mat4::from_rotation_translation(rot, pos);
        for (w, pair) in self.wheels.iter().enumerate() {
            if !(0..pat.parts.len()).any(|k| pat.parts[k].wheel == Some(w as u8) && shell.wreck().drawn(k)) {
                continue;
            }
            let wheel = &car.wheels[w];
            let hub = rot.inverse() * (wheel.hub - pos);
            let bent = shell.wheel(w, pos, rot).1;
            pair.draw(frame * Mat4::from_rotation_translation(bent * Quat::from_rotation_y(-wheel.steer) * Quat::from_rotation_x(wheel.spin), hub), out);
        }
        // no sky gets under a car that stands on its wheels
        if car.wheels.iter().all(|w| w.contact) {
            let at = car.wheels.each_ref().map(|w| w.contact_point);
            let (ahead, left) = (at[0] + at[1] - at[2] - at[3], at[0] + at[2] - at[1] - at[3]);
            let up = ahead.cross(left).normalize_or(Vec3::Y);
            let (lo, hi) = shell.hull();
            let ahead = ahead.normalize_or(Vec3::Z);
            let q = Quat::from_mat3(&bevy_math::Mat3::from_cols(up.cross(ahead), up, ahead));
            let size = Vec3::new(0.5 * (hi.x - lo.x) * 1.12, 1.0, 0.5 * (hi.z - lo.z) * 1.08);
            let mid = at.iter().sum::<Vec3>() * 0.25 + up * 0.02;
            let mesh = self.under.get_or_insert_with(|| Arc::new(shade())).clone();
            out.push(TexturedDraw { mesh, model: Mat4::from_scale_rotation_translation(size, q, mid), albedo: PLAIN.clone(), normal: None, metal_rough: None, blend: true, wet: 0.0 });
        }
        self.scraps.retain(|(s, _)| shell.scraps.iter().any(|x| Arc::ptr_eq(&x.scrap, s)));
        for x in &shell.scraps {
            if !self.scraps.iter().any(|(s, _)| Arc::ptr_eq(s, &x.scrap)) {
                let m = &x.scrap.mesh;
                self.scraps.push((x.scrap.clone(), Pair::new(pat, x.scrap.parts.iter().cloned(), &m.points, &m.normals, &m.tris, Vec3::ZERO)));
            }
            if let Some((_, pair)) = self.scraps.iter().find(|(s, _)| Arc::ptr_eq(s, &x.scrap)) {
                pair.draw(Mat4::from_rotation_translation(x.body.rot, x.body.pos), out);
            }
        }
        self.body.draw(frame, out);
    }
}
