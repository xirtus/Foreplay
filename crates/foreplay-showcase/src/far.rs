//! Coarser triangles for people and things far away.
//!
//! Somebody dressed has 200,000 triangles, which is right for a face that fills the screen and
//! far too many for somebody ten pixels tall: the GPU shades every triangle for itself, however
//! little of the picture it covers. For the distance this module keeps shorter lists of triangles
//! over the same vertices, so posing on the GPU goes on as before. In each list what hangs
//! together within a small cell of space is one vertex, and a list is only used while its cells are smaller than a pixel.
//!
//! The lists are made on a thread of their own, when a mesh is first seen from far enough away;
//! until then it is drawn whole. `FP_FAR=0` always draws everything whole.

use crate::mesh::{Mesh, Vertex, mat};
use bevy_math::Vec3;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, OnceLock};

/// Meshes with fewer triangles are always drawn whole.
const WORTH: usize = 2000;
/// The largest cell of the coarsest list, as a part of the mesh's radius, and how many halvings
/// there are below it.
const COARSEST: f32 = 0.25;
const HALVINGS: i32 = 8;
/// A list has to save this much against the finer one before it, or it is left out.
const SHORTER: f32 = 0.7;
/// Cells of this many pixels at most: a vertex moves by less than its cell is wide.
const PIXELS: f32 = 0.6;
/// What is thrown away in parts by its place in a texture cannot share vertices, and leaves
/// narrower than a cell would vanish: a palm got visibly thinner. Hair is no wider.
const WHOLE: [u32; 6] = [mat::FOLIAGE, 24, mat::CLAY_TILE, mat::COAT, mat::LEAF, mat::HAIR];

/// One list: for cells `cell` wide, in the mesh's own units.
struct Made {
    cell: f32,
    indices: Vec<u32>,
}

pub(crate) struct Step {
    cell: f32,
    pub indices: wgpu::Buffer,
    pub count: u32,
}

/// The lists of one mesh, finest first. Copies share them.
#[derive(Clone, Default)]
pub(crate) struct Far {
    steps: Arc<OnceLock<Vec<Step>>>,
    coming: Option<Arc<std::sync::Mutex<Receiver<Vec<Made>>>>>,
}

/// Whether far things get fewer triangles.
pub(crate) fn on() -> bool {
    std::env::var("FP_FAR").map_or(true, |v| v != "0")
}

/// How far away a vertex may be moved where nobody can see it.
#[derive(Clone, Copy)]
pub(crate) struct Sight {
    pub eye: Vec3,
    /// The width of a pixel one metre away.
    pub pixel: f32,
}

impl Sight {
    pub fn new(eye: Vec3, fov_deg: f32, height: u32) -> Self {
        Self { eye, pixel: 2.0 * (fov_deg.to_radians() * 0.5).tan() / height.max(1) as f32 }
    }

    /// The widest cell for something at `pos`, in metres.
    pub fn cell(&self, pos: Vec3, radius: f32) -> f32 {
        (self.eye.distance(pos) - radius).max(0.0) * self.pixel * PIXELS
    }
}

impl Far {
    /// Called each frame that `mesh` is drawn with cells up to `cell` wide, in its own units:
    /// orders the lists once they are of use, and takes them in when they are there.
    pub fn want(&mut self, device: &wgpu::Device, mesh: &Arc<Mesh>, radius: f32, cell: f32) {
        if self.steps.get().is_some() {
            return;
        }
        if let Some(rx) = &self.coming {
            let made = match rx.lock().unwrap_or_else(|e| e.into_inner()).try_recv() {
                Ok(m) => m,
                Err(std::sync::mpsc::TryRecvError::Empty) => return,
                Err(_) => Vec::new(),
            };
            use wgpu::util::DeviceExt;
            let steps = made.into_iter().map(|m| Step {
                cell: m.cell,
                indices: device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("far indices"), contents: bytemuck::cast_slice(&m.indices), usage: wgpu::BufferUsages::INDEX }),
                count: m.indices.len() as u32,
            });
            let _ = self.steps.set(steps.collect());
            self.coming = None;
        } else if mesh.indices.len() / 3 < WORTH {
            let _ = self.steps.set(Vec::new());
        } else if cell >= finest(radius) {
            let (tx, rx) = channel();
            // a mesh that nobody has any more by then is not worth the work
            let mesh = Arc::downgrade(mesh);
            maker().map(|m| m.send(Box::new(move || {
                let _ = tx.send(mesh.upgrade().map_or(Vec::new(), |m| lists(&m, radius)));
            })));
            self.coming = Some(Arc::new(std::sync::Mutex::new(rx)));
        }
    }

    /// The shortest list with cells up to `cell` wide; `None` for the whole mesh.
    pub fn step(&self, cell: f32) -> Option<&Step> {
        self.steps.get()?.iter().rev().find(|s| s.cell <= cell)
    }

    pub fn bytes(&self) -> u64 {
        self.steps.get().map_or(0, |s| s.iter().map(|s| s.indices.size()).sum())
    }
}

type Work = Box<dyn FnOnce() + Send>;

/// The thread that makes the lists, one mesh after the other.
fn maker() -> Option<&'static Sender<Work>> {
    static MAKER: OnceLock<Option<Sender<Work>>> = OnceLock::new();
    MAKER
        .get_or_init(|| {
            let (tx, rx) = channel::<Work>();
            std::thread::Builder::new().name("fp-far".into()).spawn(move || rx.into_iter().for_each(|work| work())).ok().map(|_| tx)
        })
        .as_ref()
}

fn finest(radius: f32) -> f32 {
    radius * COARSEST * 0.5f32.powi(HALVINGS)
}

/// All lists of `m` that are worth having, finest first.
fn lists(m: &Mesh, radius: f32) -> Vec<Made> {
    let mut out: Vec<Made> = Vec::new();
    if m.vertices.iter().any(|v| WHOLE.contains(&v.mat)) {
        return out;
    }
    let mut last = m.indices.len();
    for k in 0..=HALVINGS {
        let cell = finest(radius) * (1 << k) as f32;
        let indices = in_cells(&m.vertices, &m.indices, cell);
        if indices.is_empty() {
            break;
        }
        if (indices.len() as f32) < last as f32 * SHORTER {
            last = indices.len();
            out.push(Made { cell, indices });
        }
    }
    out
}

/// A fast hash for short keys.
#[derive(Default)]
struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }

    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|b| self.write_u64(u64::from(*b)));
    }

    fn write_u32(&mut self, w: u32) {
        self.write_u64(u64::from(w));
    }

    fn write_u64(&mut self, w: u64) {
        self.0 = (self.0 ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
}

type Quick = BuildHasherDefault<Mix>;

/// The triangles that are left when what hangs together within a cell `size` wide becomes one vertex:
/// the one nearest to the middle. Two materials stay apart, and so do sides that face different ways,
/// or thin things would lose one of theirs. The lists serve every pose, so an arm that lies on the coat
/// just now must not be one with it: only edges count, and vertices in the same place (a seam).
fn in_cells(vertices: &[Vertex], indices: &[u32], size: f32) -> Vec<u32> {
    const NONE: u32 = u32::MAX;
    fn root(up: &mut [u32], mut i: u32) -> u32 {
        while up[i as usize] != i {
            up[i as usize] = up[up[i as usize] as usize];
            i = up[i as usize];
        }
        i
    }
    let key = |v: &Vertex| {
        let n = Vec3::from(v.normal);
        let side = (0..3).max_by(|a, b| n[*a].abs().total_cmp(&n[*b].abs())).unwrap_or(0);
        ((Vec3::from(v.pos) / size).floor().to_array().map(|x| x as i32 as u32), v.mat << 3 | side as u32 * 2 | u32::from(n[side] < 0.0))
    };
    let mut cells: HashMap<([u32; 3], u32), u32, Quick> = HashMap::with_capacity_and_hasher(vertices.len() / 8, Quick::default());
    let mut places: HashMap<([u32; 3], u32), u32, Quick> = HashMap::with_capacity_and_hasher(vertices.len(), Quick::default());
    // the cell of each vertex, and the vertex it is one with
    let mut cell = vec![NONE; vertices.len()];
    let mut up: Vec<u32> = (0..vertices.len() as u32).collect();
    for &i in indices {
        if cell[i as usize] != NONE {
            continue;
        }
        let v = &vertices[i as usize];
        let next = cells.len() as u32;
        let c = *cells.entry(key(v)).or_insert(next);
        cell[i as usize] = c;
        let first = *places.entry((v.pos.map(f32::to_bits), c)).or_insert(i);
        up[i as usize] = root(&mut up, first);
    }
    for t in indices.chunks_exact(3) {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            if cell[a as usize] == cell[b as usize] {
                let (a, b) = (root(&mut up, a), root(&mut up, b));
                up[a as usize] = b;
            }
        }
    }
    // of each root: its best vertex and how far that is from the middle of the cell
    let mut best = vec![(NONE, f32::MAX); vertices.len()];
    for i in 0..vertices.len() as u32 {
        if cell[i as usize] == NONE {
            continue;
        }
        let at = Vec3::from(vertices[i as usize].pos) / size;
        let far = at.distance_squared(at.floor() + 0.5);
        let r = root(&mut up, i) as usize;
        if far < best[r].1 {
            best[r] = (i, far);
        }
    }
    let mut seen: HashSet<[u32; 3], Quick> = HashSet::with_capacity_and_hasher(cells.len() * 2, Quick::default());
    let mut out = Vec::new();
    for t in indices.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|k| root(&mut up, t[k]));
        if a == b || b == c || c == a {
            continue;
        }
        // the same triangle starts at the same corner
        let t = if a < b && a < c { [a, b, c] } else if b < c { [b, c, a] } else { [c, a, b] };
        if seen.insert(t) {
            out.extend(t.map(|c| best[c as usize].0));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ball of radius 1 with `n` rings.
    fn ball(n: u32) -> Mesh {
        let mut m = Mesh::new();
        for j in 0..=n {
            for i in 0..=2 * n {
                let (u, v) = (i as f32 / n as f32 * std::f32::consts::PI, j as f32 / n as f32 * std::f32::consts::PI);
                let p = Vec3::new(v.sin() * u.cos(), v.cos(), v.sin() * u.sin());
                m.vertices.push(Vertex { pos: p.into(), normal: p.into(), mat: mat::FABRIC, ..Vertex::default() });
                if j < n && i < 2 * n {
                    let a = j * (2 * n + 1) + i;
                    let b = a + 2 * n + 1;
                    m.indices.extend([a, a + 1, b, a + 1, b + 1, b]);
                }
            }
        }
        m
    }

    #[test]
    fn far_lists_get_shorter_and_keep_the_shape() {
        let m = ball(200);
        let made = lists(&m, 1.0);
        assert!(made.len() >= 5, "{}", made.len());
        let area = |ix: &[u32]| ix.chunks_exact(3).map(|t| { let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(m.vertices[t[k] as usize].pos)); (b - a).cross(c - a).length() * 0.5 }).sum::<f32>();
        let whole = area(&m.indices);
        let mut last = m.indices.len();
        for l in &made {
            assert!(l.indices.len() < last && l.indices.len() % 3 == 0);
            last = l.indices.len();
            // about as much to see as before, from cells as fine as they are used
            if l.cell < 0.1 {
                let share = area(&l.indices) / whole;
                assert!((0.95..1.05).contains(&share), "cells of {}: {share}", l.cell);
            }
            // nothing turned inside out
            let turned = l.indices.chunks_exact(3).filter(|t| { let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(m.vertices[t[k] as usize].pos)); (b - a).cross(c - a).normalize_or_zero().dot((a + b + c).normalize_or_zero()) * wind(&m) < -0.2 }).count();
            assert!(turned * 100 < l.indices.len() / 3, "cells of {}: {turned} turned", l.cell);
        }
        assert!(last < m.indices.len() / 200, "{last}");
    }

    /// Which way the triangles of a [`ball`] go round, seen from outside.
    fn wind(m: &Mesh) -> f32 {
        let t = &m.indices[m.indices.len() / 2..][..3];
        let [a, b, c] = [0, 1, 2].map(|k| Vec3::from(m.vertices[t[k] as usize].pos));
        (b - a).cross(c - a).dot(a).signum()
    }

    #[test]
    fn a_thin_sheet_keeps_both_sides() {
        let mut m = Mesh::new();
        for side in [1.0f32, -1.0] {
            let first = m.vertices.len() as u32;
            for j in 0..50 {
                for i in 0..50 {
                    m.vertices.push(Vertex { pos: [i as f32 * 0.02, 0.0005 * side, j as f32 * 0.02], normal: [0.0, side, 0.0], mat: mat::FABRIC, ..Vertex::default() });
                    if i < 49 && j < 49 {
                        let a = first + j * 50 + i;
                        m.indices.extend(if side > 0.0 { [a, a + 50, a + 1, a + 1, a + 50, a + 51] } else { [a, a + 1, a + 50, a + 1, a + 51, a + 50] });
                    }
                }
            }
        }
        let far = in_cells(&m.vertices, &m.indices, 0.1);
        let up = far.iter().filter(|i| m.vertices[**i as usize].normal[1] > 0.0).count();
        assert!(up == far.len() / 2 && up > 0 && far.len() < m.indices.len() / 10, "{up} of {}", far.len());
    }

    #[test]
    fn what_only_touches_stays_apart() {
        // two balls that touch; in another pose one of them is far away
        let (a, mut m) = (ball(60), ball(60));
        let first = m.vertices.len() as u32;
        m.vertices.extend(a.vertices.iter().map(|v| Vertex { pos: [v.pos[0] + 1.98, v.pos[1], v.pos[2]], ..*v }));
        m.indices.extend(a.indices.iter().map(|i| i + first));
        for size in [0.12, 0.2, 0.5] {
            let far = in_cells(&m.vertices, &m.indices, size);
            assert!(far.len() < m.indices.len() / 2);
            assert!(far.chunks_exact(3).all(|t| t.iter().all(|i| *i < first) || t.iter().all(|i| *i >= first)), "cells of {size}");
        }
    }

    #[test]
    fn leaves_stay_whole() {
        for kind in [mat::FOLIAGE, mat::LEAF, mat::HAIR] {
            let mut m = ball(60);
            m.vertices.iter_mut().for_each(|v| v.mat = kind);
            assert!(lists(&m, 1.0).is_empty());
        }
    }

    #[test]
    fn near_things_are_drawn_whole() {
        let s = Sight { eye: Vec3::ZERO, pixel: 0.001 };
        assert_eq!(s.cell(Vec3::X, 2.0), 0.0);
        assert!((s.cell(Vec3::X * 52.0, 2.0) - 0.03).abs() < 1e-6);
    }
}
