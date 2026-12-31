// SPDX-License-Identifier: MPL-2.0
//! A light drawing of a vehicle for looking at from afar.
//!
//! Its parts are thinned until their surface would leave its place by more than can be seen, what
//! is too small to be seen is left out, and so is what nobody can see from any side.

use crate::coarse::{Sheets, coarsen_for_show};
use crate::shape::Quick;
use bevy_math::{Vec2, Vec3};
use rayon::prelude::*;

/// One part as it is drawn from near, its triangles counted from its own first point.
#[derive(Clone, Debug)]
pub struct Near<'a> {
    pub id: u32,
    pub points: &'a [Vec3],
    pub tris: Vec<[u32; 3]>,
    /// One can look through it.
    pub clear: bool,
    /// How many times further than others its surface may leave its place: what is dull or dark
    /// shows less than paint with the sky in it.
    pub loose: f32,
}

/// The same part for looking at from afar.
#[derive(Clone, Debug)]
pub struct Far {
    pub id: u32,
    pub points: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub tris: Vec<[u32; 3]>,
}

/// Edges up to `size` metres, the surface nowhere more than about `off` from its place.
#[must_use]
pub fn afar(parts: &[Near], size: f32, off: f32) -> Vec<Far> {
    let mut far: Vec<(Far, bool)> = parts.par_iter().with_max_len(1).filter_map(|p| Some((thin(p, size, off * p.loose)?, p.clear))).collect();
    let seen = seen(&far);
    for ((f, _), seen) in far.iter_mut().zip(seen) {
        // what touches something seen stays, so that no hole opens between two pixels
        let mut on = vec![false; f.points.len()];
        let key = |p: Vec3| p.to_array().map(f32::to_bits);
        let mut held = std::collections::HashSet::new();
        for (t, _) in f.tris.iter().zip(&seen).filter(|(_, s)| **s) {
            for i in t {
                on[*i as usize] = true;
                held.insert(key(f.points[*i as usize]));
            }
        }
        f.tris.retain(|t| t.iter().any(|i| on[*i as usize] || held.contains(&key(f.points[*i as usize]))));
        let mut name = vec![u32::MAX; f.points.len()];
        let mut from = vec![];
        for i in f.tris.iter_mut().flatten() {
            let n = &mut name[*i as usize];
            if *n == u32::MAX {
                *n = from.len() as u32;
                from.push(*i as usize);
            }
            *i = *n;
        }
        f.points = from.iter().map(|i| f.points[*i]).collect();
        f.normals = from.iter().map(|i| f.normals[*i]).collect();
    }
    far.into_iter().map(|f| f.0).filter(|f| !f.tris.is_empty()).collect()
}

fn thin(p: &Near, size: f32, off: f32) -> Option<Far> {
    let (lo, hi) = p.tris.iter().flatten().map(|i| p.points[*i as usize]).fold((Vec3::MAX, Vec3::MIN), |(l, h), q| (l.min(q), h.max(q)));
    if p.tris.is_empty() || lo.distance(hi) < 2.5 * off {
        return None;
    }
    // sewn up where creases have split it
    let mut name: Quick<[i32; 3], u32> = Quick::with_capacity_and_hasher(p.points.len(), Default::default());
    let mut points = vec![];
    let sewn: Vec<u32> = p.points.iter().map(|q| *name.entry((*q * 1e5).round().as_ivec3().to_array()).or_insert_with(|| {
        points.push(*q);
        points.len() as u32 - 1
    })).collect();
    let tris: Vec<[u32; 3]> = p.tris.iter().map(|t| t.map(|i| sewn[i as usize])).filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).collect();
    let c = coarsen_for_show(&Sheets { part: vec![0; tris.len()], points, tris }, size, off).sheets;
    let (points, normals, tris) = crate::live::creased(&c.points, &c.tris);
    Some(Far { id: p.id, points, normals, tris })
}

/// Pixels to a side when it is asked what can be seen.
const WIDE: usize = 360;

/// Which triangles can be seen from some side, for each part.
fn seen(parts: &[(Far, bool)]) -> Vec<Vec<bool>> {
    let (lo, hi) = parts.iter().flat_map(|(f, _)| &f.points).fold((Vec3::MAX, Vec3::MIN), |(l, h), q| (l.min(*q), h.max(*q)));
    let (middle, half) = (0.5 * (lo + hi), 0.5 * lo.distance(hi) + 0.01);
    // all round low and high, from above, and from below for a car on its side
    let around = |n: usize, up: f32| (0..n).map(move |k| (std::f32::consts::TAU * (k as f32 + 0.25) / n as f32, up));
    let sides: Vec<(f32, f32)> = around(12, 0.10).chain(around(8, 0.55)).chain(around(1, 1.45)).chain(around(4, -0.7)).collect();
    let views: Vec<Vec<Vec<bool>>> = sides.par_iter().map(|&(turn, up)| {
        let out = Vec3::new(turn.cos() * up.cos(), up.sin(), turn.sin() * up.cos());
        let right = out.cross(Vec3::Y).normalize_or(Vec3::X);
        let top = right.cross(out);
        let place = |p: Vec3| {
            let d = p - middle;
            Vec3::new((d.dot(right) / half + 1.0) * 0.5 * WIDE as f32, (d.dot(top) / half + 1.0) * 0.5 * WIDE as f32, d.dot(out))
        };
        let mut near = vec![f32::MIN; WIDE * WIDE];
        for (f, _) in parts.iter().filter(|(_, clear)| !clear) {
            for t in &f.tris {
                fill(t.map(|i| place(f.points[i as usize])), |at, z| near[at] = near[at].max(z));
            }
        }
        parts.iter().map(|(f, _)| f.tris.iter().map(|t| {
            let mut seen = false;
            fill(t.map(|i| place(f.points[i as usize])), |at, z| seen |= z + 1e-3 >= near[at]);
            seen
        }).collect()).collect()
    }).collect();
    parts.iter().enumerate().map(|(k, (f, _))| (0..f.tris.len()).map(|t| views.iter().any(|v| v[k][t])).collect()).collect()
}

/// Every pixel whose middle lies in the triangle, or the one it lies in if it is that small.
fn fill(t: [Vec3; 3], mut pixel: impl FnMut(usize, f32)) {
    let [a, b, c] = t.map(|p| Vec2::new(p.x, p.y));
    let area = (b - a).perp_dot(c - a);
    let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
    let last = WIDE as f32 - 1.0;
    let (x0, y0) = (lo.x.clamp(0.0, last) as usize, lo.y.clamp(0.0, last) as usize);
    let (x1, y1) = (hi.x.clamp(0.0, last) as usize, hi.y.clamp(0.0, last) as usize);
    let mut any = false;
    if area.abs() > 1e-6 {
        for y in y0..=y1 {
            for x in x0..=x1 {
                let p = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
                let (u, v) = ((b - p).perp_dot(c - p) / area, (c - p).perp_dot(a - p) / area);
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 {
                    any = true;
                    pixel(y * WIDE + x, u * t[0].z + v * t[1].z + (1.0 - u - v) * t[2].z);
                }
            }
        }
    }
    if !any {
        let m = (t[0] + t[1] + t[2]) / 3.0;
        pixel(m.y.clamp(0.0, last) as usize * WIDE + m.x.clamp(0.0, last) as usize, t[0].z.max(t[1].z).max(t[2].z));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box of `n` by `n` squares to a side.
    fn cube(half: f32, n: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
        let (mut p, mut t) = (vec![], vec![]);
        for (a, s) in [(0, 1.0), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0f32)] {
            let from = p.len() as u32;
            for i in 0..=n {
                for k in 0..=n {
                    let (u, v) = (2.0 * i as f32 / n as f32 - 1.0, 2.0 * k as f32 / n as f32 - 1.0);
                    let mut q = [0.0; 3];
                    (q[a], q[(a + 1) % 3], q[(a + 2) % 3]) = (s * half, u * half, s * v * half);
                    p.push(Vec3::from(q));
                    if i < n && k < n {
                        let c = from + (i * (n + 1) + k) as u32;
                        let d = c + n as u32 + 1;
                        t.extend([[c, d, d + 1], [c, d + 1, c + 1]]);
                    }
                }
            }
        }
        (p, t)
    }

    /// A closed box hides what is in it, a glass one does not; a crumb is left out.
    #[test]
    fn what_nobody_sees_is_left_out() {
        let ((shell, st), (inside, it), (crumb, ct)) = (cube(1.0, 20), cube(0.4, 8), cube(0.005, 2));
        let crumb: Vec<Vec3> = crumb.iter().map(|p| *p + Vec3::Y * 1.2).collect();
        for clear in [false, true] {
            let parts = [Near { id: 7, points: &shell, tris: st.clone(), clear, loose: 1.0 }, Near { id: 8, points: &inside, tris: it.clone(), clear: false, loose: 1.0 }, Near { id: 9, points: &crumb, tris: ct.clone(), clear: false, loose: 1.0 }];
            let far = afar(&parts, 0.4, 0.02);
            assert_eq!(far.iter().map(|f| f.id).collect::<Vec<_>>(), if clear { vec![7, 8] } else { vec![7] });
            let f = &far[0];
            assert!(f.tris.len() * 5 < st.len(), "{} of {}", f.tris.len(), st.len());
            let area: f32 = f.tris.iter().map(|t| 0.5 * (f.points[t[1] as usize] - f.points[t[0] as usize]).cross(f.points[t[2] as usize] - f.points[t[0] as usize]).length()).sum();
            assert!((area - 24.0).abs() < 0.2, "{area} square metres");
            assert!(f.points.iter().zip(&f.normals).all(|(p, n)| p.dot(*n) > 0.9));
        }
    }

    /// Every car is still itself from afar, and light.
    #[test]
    #[ignore = "builds a car, prints numbers"]
    fn a_car_from_afar() {
        let p = crate::live::Pattern::new(&crate::CARS[0]);
        let parts: Vec<Near> = p.parts.iter().enumerate().map(|(k, q)| Near { id: k as u32, points: &p.skin.points[q.points.start as usize..q.points.end as usize], tris: p.skin.tris[q.tris.start as usize..q.tris.end as usize].iter().map(|t| t.map(|i| i - q.points.start)).collect(), clear: matches!(q.finish, crate::kit::Finish::Glass | crate::kit::Finish::Pane | crate::kit::Finish::LampGlass), loose: 1.0 }).collect();
        for (size, off) in [(0.0, 0.0), (0.15, 0.006), (0.4, 0.02)] {
            let t = std::time::Instant::now();
            let far = afar(&parts, size, off);
            println!("{size} {off}: {} of {} parts, {} of {} triangles, {:.2} s", far.len(), parts.len(), far.iter().map(|f| f.tris.len()).sum::<usize>(), p.skin.tris.len(), t.elapsed().as_secs_f32());
            let mut most: Vec<_> = far.iter().map(|f| (f.tris.len(), parts[f.id as usize].tris.len(), &p.parts[f.id as usize].name)).collect();
            most.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            println!("{:?}", &most[..14]);
        }
    }
}
