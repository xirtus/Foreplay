// SPDX-License-Identifier: MPL-2.0
//! Seams on upholstery: rows of stitches and piping, laid on a seat that is already there.
//!
//! A seam is where a function over the seat crosses zero, so any seat of any car can have one
//! without its shape knowing: `|p| p.x - 0.4` is a seam along the car. Lay the result with
//! `Bench::rides` on the same part, and it crumples and comes off with it.
//!
//! ```text
//! let seams = stitch::rows(&seat, |p| (p.x - middle).abs() - 0.15, |_, n| n.y > 0.1, 0.005);
//! b.rides("front seat stitches ~", seams, Finish::Lining, 0.02, "front seat cushion ~");
//! ```

use crate::shape::Mesh;
use bevy_math::Vec3;
use std::collections::HashMap;
use std::f32::consts::PI;

/// Points on a mesh with the way the mesh faces there.
pub type Line = Vec<(Vec3, Vec3)>;

/// The lines along which `f` is zero, where `here` (place, way it faces) says so.
#[must_use]
pub fn lines(on: &Mesh, f: impl Fn(Vec3) -> f32, here: impl Fn(Vec3, Vec3) -> bool) -> Vec<Line> {
    let value: Vec<f32> = on.points.iter().map(|p| f(*p) + 1e-7).collect();
    // some meshes are wound inside out; a seat holds stuffing, so its volume tells
    let middle = on.points.iter().sum::<Vec3>() / on.points.len().max(1) as f32;
    let full: f32 = on.tris.iter().map(|t| { let [a, b, c] = t.map(|i| on.points[i as usize] - middle); a.dot(b.cross(c)) }).sum();
    let facing: Vec<Vec3> = on.normals().into_iter().map(|n| if full < 0.0 { -n } else { n }).collect();
    // the line crosses two edges of a triangle; edges are shared, so the pieces chain up
    let mut at: HashMap<[u32; 2], (Vec3, Vec3)> = HashMap::new();
    let mut next: HashMap<[u32; 2], Vec<[u32; 2]>> = HashMap::new();
    for t in &on.tris {
        let mut ends = vec![];
        for k in 0..3 {
            let (i, j) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
            let (a, b) = (value[i as usize], value[j as usize]);
            if (a < 0.0) != (b < 0.0) {
                let s = a / (a - b);
                let p = on.points[i as usize].lerp(on.points[j as usize], s);
                let n = facing[i as usize].lerp(facing[j as usize], s).normalize_or(Vec3::Y);
                if here(p, n) {
                    at.insert([i, j], (p, n));
                    ends.push([i, j]);
                }
            }
        }
        if let [a, b] = ends[..] {
            next.entry(a).or_default().push(b);
            next.entry(b).or_default().push(a);
        }
    }
    // open ends first, then what is left are rings; sorted, so that every run gives the same
    let mut keys: Vec<[u32; 2]> = next.keys().copied().collect();
    keys.sort_by_key(|k| (next[k].len(), *k));
    let mut done: HashMap<[u32; 2], bool> = HashMap::new();
    let mut out = vec![];
    for k in keys {
        let mut line = vec![];
        let mut here = Some(k);
        while let Some(k) = here {
            if done.insert(k, true).is_some() {
                break;
            }
            line.push(at[&k]);
            here = next[&k].iter().copied().find(|n| !done.contains_key(n));
        }
        if line.len() > 2 {
            out.push(line);
        }
    }
    out
}

/// Places `step` apart along a line.
fn walk(line: &Line, step: f32) -> Line {
    let mut out = vec![line[0]];
    let mut left = step;
    for w in line.windows(2) {
        let long = w[0].0.distance(w[1].0);
        let mut t = left;
        while t <= long {
            let s = t / long;
            out.push((w[0].0.lerp(w[1].0, s), w[0].1.lerp(w[1].1, s).normalize_or(Vec3::Y)));
            t += step;
        }
        left = t - long;
    }
    out
}

/// Two rows of stitches, `apart` metres either side of the seam where `f` is zero (`f` in metres).
#[must_use]
pub fn rows(on: &Mesh, f: impl Fn(Vec3) -> f32, here: impl Fn(Vec3, Vec3) -> bool, apart: f32) -> Mesh {
    let mut m = Mesh::default();
    for side in [-apart, apart] {
        for line in lines(on, |p| f(p) - side, &here) {
            m.add(&stitches(&line, 0.0055, 0.00055));
        }
    }
    m
}

/// One row: stitches `long` metres apart of a thread of radius `r`, each pulled down at both ends.
#[must_use]
pub fn stitches(line: &Line, long: f32, r: f32) -> Mesh {
    let spots = walk(line, long / 8.0);
    let mut m = Mesh::default();
    for s in spots.chunks_exact(8) {
        // three quarters on top, then through the hide
        let thread: Vec<Vec3> = s[..7].iter().enumerate().map(|(k, (p, n))| *p + *n * (r * (1.3 * (k as f32 / 6.0 * PI).sin().max(0.0).sqrt() - 1.0))).collect();
        m.add(&Mesh::tube(&thread, r, 12));
    }
    m
}

/// A piped edge: a cord of radius `r` in a sleeve of the same hide, sunk by a third.
#[must_use]
pub fn piping(on: &Mesh, f: impl Fn(Vec3) -> f32, here: impl Fn(Vec3, Vec3) -> bool, r: f32) -> Mesh {
    let mut m = Mesh::default();
    for line in lines(on, f, here) {
        let cord: Vec<Vec3> = walk(&line, 0.008).iter().map(|(p, n)| *p + *n * (r * 0.35)).collect();
        if cord.len() > 2 {
            m.add(&Mesh::tube(&cord, r, 10));
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seam_lies_on_the_seat_and_is_whole() {
        let seat = Mesh::block(Vec3::new(0.25, 0.08, 0.25), 0.03);
        let up = |_: Vec3, n: Vec3| n.y > 0.5;
        let l = lines(&seat, |p| p.x - 0.1, up);
        assert_eq!(l.len(), 1, "one seam, not {}", l.len());
        let long: f32 = l[0].windows(2).map(|w| w[0].0.distance(w[1].0)).sum();
        assert!((0.40..0.52).contains(&long), "{long}");
        let m = rows(&seat, |p| p.x - 0.1, up, 0.005);
        let far = m.points.iter().map(|p| [(p.y - 0.08).abs(), ((p.x - 0.1).abs() - 0.005).abs()]).fold([0.0f32; 2], |a, b| [a[0].max(b[0]), a[1].max(b[1])]);
        assert!(far[0] < 0.03 && far[1] < 0.0008, "off the seam by {far:?}");
        // about 80 stitches to a row
        assert!((100..200).contains(&(m.tris.len() / Mesh::tube(&[0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0].map(|z| Vec3::Z * z), 0.1, 12).tris.len())));
        assert!(!piping(&seat, |p| p.x - 0.1, up, 0.004).tris.is_empty());
    }
}
