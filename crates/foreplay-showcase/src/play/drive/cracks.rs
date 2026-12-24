//! Webs of cracks drawn on a windscreen: straight runs away from the blow, wandering a little and
//! ending at the frame, joined by crooked chords that lie closer the nearer they are to it, and
//! glass crushed white in the middle.

use crate::mesh::{Mesh, Vertex, mat};
use bevy_math::{Vec2, Vec3};
use foreplay_crumple::live::Pattern;
use foreplay_crumple::live::crack::{Crack, laminated};
use std::f32::consts::TAU;

/// A place on the glass: a triangle and the shares of its second and third corner.
type Spot = (u32, f32, f32);

/// The web of one crack, on the glass as built; it bends with the pane.
#[derive(Clone, Debug)]
pub struct Web {
    pub of: Crack,
    /// Both ends of a line and how wide it is (m).
    lines: Vec<(Spot, Spot, f32)>,
    /// Glass crushed white round the blow: triangles, and how white.
    dust: Vec<([Spot; 3], f32)>,
}

fn chance(k: u32) -> f32 {
    let h = k.wrapping_mul(2_654_435_761);
    let h = (h ^ (h >> 15)).wrapping_mul(2_246_822_519);
    ((h ^ (h >> 13)) % 4096) as f32 / 4096.0
}

impl Web {
    #[must_use]
    pub fn new(pat: &Pattern, of: Crack) -> Option<Self> {
        let p = &pat.skin.points;
        let tris: Vec<u32> = pat.parts.iter().filter(|x| laminated(&x.name)).flat_map(|x| x.tris.clone()).collect();
        let corners = |t: u32| pat.skin.tris[t as usize].map(|i| p[i as usize]);
        let near = *tris.iter().min_by(|a, b| {
            let d = |t: u32| (corners(t).iter().sum::<Vec3>() / 3.0).distance_squared(of.at);
            d(**a).total_cmp(&d(**b))
        })?;
        let [a, b, c] = corners(near);
        // outwards is up on any windscreen
        let n = (b - a).cross(c - a).normalize_or_zero();
        let n = if n.y < 0.0 { -n } else { n };
        let (x, y) = (Vec3::X.reject_from(n).normalize_or(Vec3::X), n.cross(Vec3::X).normalize_or(Vec3::Y));
        // only what the web may reach
        let tris: Vec<(u32, [Vec3; 3])> = tris.into_iter().map(|t| (t, corners(t))).filter(|(_, c)| c.iter().any(|v| v.distance(of.at) < 1.35 * of.size + 0.25)).collect();
        let spot = |at: Vec2| -> Option<Spot> {
            let from = of.at + x * at.x + y * at.y + n * 0.3;
            tris.iter().filter_map(|(t, [a, b, c])| {
                let (e, f) = (*b - *a, *c - *a);
                let q = (-n).cross(f);
                let det = e.dot(q);
                if det.abs() < 1e-10 {
                    return None;
                }
                let s = from - *a;
                let u = s.dot(q) / det;
                let r = s.cross(e);
                let v = (-n).dot(r) / det;
                let far = f.dot(r) / det;
                (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0002 && (0.0..0.7).contains(&far)).then_some((far, (*t, u, v)))
            }).min_by(|a, b| a.0.total_cmp(&b.0)).map(|h| h.1)
        };
        let seed = (of.at.x * 977.0) as i32 as u32 ^ ((of.at.z * 1409.0) as i32 as u32).rotate_left(9);
        let c = |k: u32| chance(seed.wrapping_add(k));
        let rays = 23 + (c(1) * 9.0) as u32;
        let reach = 1.35 * of.size;
        // how far out the chords lie, ever further apart
        let mut rings = vec![0.012f32];
        while let Some(r) = rings.last().map(|r| r * 1.24 + 0.009).filter(|r| *r < reach) {
            rings.push(r);
        }
        let (mut lines, mut dust) = (vec![], vec![]);
        let mut last: Vec<Option<Spot>> = vec![];
        for k in 0..=rays {
            let i = k % rays;
            let turn = (i as f32 + 0.6 * c(10 + i)) / rays as f32 * TAU;
            // a few run far, most stop early
            let long = reach * (0.22 + 0.78 * c(40 + i).powi(2));
            let mut bend = 0.0;
            let mut on = true;
            let mut run: Vec<Option<Spot>> = vec![];
            for (j, r) in rings.iter().enumerate() {
                bend += (c(100 + 31 * i + j as u32) - 0.5) * 0.16;
                // no two corners as far out: chips, not a spider's web
                let r = &(r * (0.84 + 0.32 * c(3000 + 41 * i + j as u32)));
                let (s, co) = (turn + bend).sin_cos();
                let here = if on && *r <= long { spot(Vec2::new(co, s) * *r) } else { None };
                on &= here.is_some();
                run.push(here);
            }
            if k < rays {
                let thick = |j: usize| 0.0034 - 0.0018 * (j as f32 / rings.len() as f32);
                lines.extend(run.windows(2).enumerate().filter_map(|(j, w)| Some((w[0]?, w[1]?, thick(j)))));
            }
            for (j, (a, b)) in last.iter().zip(&run).enumerate() {
                // some chords are missing, more of them further out
                let gone = 0.25 + 1.1 * rings[j] / of.size;
                if let (Some(a), Some(b)) = (a, b)
                    && c(900 + 37 * k + j as u32) > gone
                {
                    lines.push((*a, *b, 0.0018));
                }
                if let (Some(a), Some(b), Some(Some(d)), Some(Some(e))) = (a, b, last.get(j + 1), run.get(j + 1))
                    && c(5000 + 43 * k + j as u32) > 2.6 * rings[j] / of.size
                {
                    let white = 0.55 * (1.0 - rings[j] / of.size) * (0.4 + 0.6 * c(7000 + 47 * k + j as u32));
                    dust.push(([*a, *b, *e], white));
                    dust.push(([*a, *e, *d], white));
                }
            }
            last = run;
        }
        (!lines.is_empty()).then_some(Self { of, lines, dust })
    }
}

/// All webs as one mesh, on the points of the bent skin.
#[must_use]
pub fn mesh(webs: &[Web], pat: &Pattern, points: &[Vec3]) -> Mesh {
    let mut m = Mesh::default();
    let at = |(t, u, v): Spot| {
        let [a, b, c] = pat.skin.tris[t as usize].map(|i| points[i as usize]);
        (a + (b - a) * u + (c - a) * v, (b - a).cross(c - a).normalize_or(Vec3::Y))
    };
    for (a, b, wide) in webs.iter().flat_map(|w| &w.lines) {
        let ((a, n), (b, _)) = (at(*a), at(*b));
        let side = n.cross(b - a).normalize_or_zero() * (0.5 * wide);
        let base = m.vertices.len() as u32;
        for p in [a - side, a + side, b + side, b - side] {
            m.vertices.push(Vertex { pos: (p + n * 0.001).to_array(), normal: n.to_array(), uv: [0.0; 2], color: [0.86, 0.90, 0.90, 0.75], mat: mat::METAL, aux: 0.0, wind: 0.6, ao: 1.0 });
        }
        m.indices.extend([0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2].map(|i| base + i));
    }
    for (t, white) in webs.iter().flat_map(|w| &w.dust) {
        let base = m.vertices.len() as u32;
        for (p, n) in t.map(at) {
            m.vertices.push(Vertex { pos: (p + n * 0.0005).to_array(), normal: n.to_array(), uv: [0.0; 2], color: [0.80, 0.84, 0.84, *white], mat: mat::METAL, aux: 0.0, wind: 0.6, ao: 1.0 });
        }
        m.indices.extend([0, 1, 2, 0, 2, 1].map(|i| base + i));
    }
    m
}
