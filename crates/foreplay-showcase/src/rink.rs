//! The rinks in the meadow, as models: ice, or asphalt for wheels, on a low
//! pad, boards all round with a gate and a ramp, and behind the goals clear
//! panes or a chain-link fence. Where they stand is [`crate::grounds`]'.

use crate::grounds::{Field, Floor, CORNER, OVER, RINK};
use crate::mesh::{mat, Mesh, Vertex};
use crate::play::things::{noise, Build, Stuff};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::FRAC_PI_2;

/// How high the boards are, how wide the gate and how long the ramp (m).
pub const HIGH: f32 = 1.07;
pub const GATE: f32 = 1.5;
pub const RAMP: f32 = 1.3;
/// The boards' thickness, and the panes' height over them.
const THICK: f32 = 0.07;
const PANE: f32 = 1.5;

/// The place `t` (0 to 1) of the way round the ice, `out` metres past its
/// edge, and the way out. It begins and ends at the gate.
#[must_use]
pub fn round(t: f32, out: f32) -> (Vec2, Vec2) {
    let (x, y) = (RINK.x - CORNER, RINK.y - CORNER);
    let bend = FRAC_PI_2 * CORNER;
    let whole = 4.0 * (x + y + bend);
    let mut s = t.clamp(0.0, 1.0) * whole;
    // Straight from the middle of a long side, then corner, short side, ...
    let legs = [(y, true), (bend, false), (2.0 * x, true), (bend, false), (2.0 * y, true), (bend, false), (2.0 * x, true), (bend, false), (y, true)];
    let (mut at, mut angle) = (Vec2::new(RINK.x, 0.0), 0.0f32);
    for (long, straight) in legs {
        let d = s.min(long);
        if straight {
            at += Vec2::from_angle(angle + FRAC_PI_2) * d;
        } else {
            let c = at - Vec2::from_angle(angle) * CORNER;
            angle += d / CORNER;
            at = c + Vec2::from_angle(angle) * CORNER;
        }
        s -= d;
        if s <= 0.0 {
            break;
        }
    }
    let n = Vec2::from_angle(angle);
    (at + n * out, n)
}

/// How far round it is.
fn whole() -> f32 {
    4.0 * (RINK.x + RINK.y - 2.0 * CORNER + FRAC_PI_2 * CORNER)
}

/// Points along the middle of the boards, from one side of the gate to the
/// other.
#[must_use]
pub fn boards() -> Vec<Vec2> {
    let g = 0.5 * GATE / whole();
    (0..=110).map(|i| round(g + (1.0 - 2.0 * g) * i as f32 / 110.0, 0.5 * THICK).0).collect()
}

/// A band along the way round, `t0` to `t1`, with a cross section of points
/// (out, up) and their colours.
fn band(m: &mut Mesh, (t0, t1): (f32, f32), section: &[(f32, f32, Vec3)], stuff: Stuff) {
    let n = ((t1 - t0) * whole() / 0.16).ceil().max(1.0) as usize;
    // Every face its own points, so that edges stay sharp; both ends closed.
    for w in section.windows(2) {
        let all: Vec<(Vec3, Vec3)> = (0..=1)
            .flat_map(|k| {
                let (out, up, c) = w[k];
                (0..=n).map(move |i| {
                    let t = t1 + (t0 - t1) * i as f32 / n as f32;
                    let (p, _) = round(t, out);
                    // Panels stand a little unevenly, and are scuffed below.
                    let s = t * whole();
                    let seam = 1.0 - 0.35 * f32::from((s / 2.4).fract() * 2.4 < 0.016);
                    let q = Vec3::new(p.x, up, p.y);
                    let used = 1.0 - 0.22 * noise(q * Vec3::new(1.7, 9.0, 1.7)) * (1.2 - up).clamp(0.0, 1.0);
                    (q + Vec3::Y * 0.004 * (noise(Vec3::new((s / 2.4).floor(), 1.0, 5.0)) - 0.5), c * (seam * used))
                })
            })
            .collect();
        m.painted(2, n + 1, false, &all, stuff);
    }
    let first = section[0];
    for (t, flip) in [(t0, false), (t1, true)] {
        let ring: Vec<Vec3> = section
            .iter()
            .map(|(out, up, _)| {
                let p = round(t, *out).0;
                Vec3::new(p.x, *up, p.y)
            })
            .collect();
        let n = (round(t, 0.0).1.perp() * if flip { 1.0 } else { -1.0 }).normalize();
        let tris: Vec<[u32; 3]> = (1..ring.len() as u32 - 1)
            .map(|i| {
                let [a, b, c] = [0, i, i + 1].map(|k| ring[k as usize]);
                if (b - a).cross(c - a).dot(Vec3::new(n.x, 0.0, n.y)) > 0.0 { [0, i, i + 1] } else { [0, i + 1, i] }
            })
            .collect();
        m.add(&ring, &vec![Vec3::new(n.x, 0.0, n.y); ring.len()], &vec![first.2; ring.len()], &tris, stuff);
    }
}

/// A bar between two places, `wide` across and `thick` along `up`.
fn bar(m: &mut Mesh, a: Vec3, b: Vec3, up: Vec3, (wide, thick): (f32, f32), c: Vec3, stuff: Stuff) {
    let along = (b - a).normalize_or(Vec3::X);
    let side = along.cross(up).normalize_or(Vec3::Z);
    let up = side.cross(along);
    let corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].map(|(x, y): (f32, f32)| side * (x * wide) + up * (y * thick));
    for k in 0..4 {
        let (p, q) = (corners[k], corners[(k + 1) % 4]);
        let n = (p + q).normalize_or(up);
        let at = [a + p, b + p, b + q, a + q];
        let flat = (at[1] - at[0]).cross(at[2] - at[0]).dot(n) > 0.0;
        let tris = if flat { [[0, 1, 2], [0, 2, 3]] } else { [[0, 2, 1], [0, 3, 2]] };
        let shade = |p: Vec3| c * (0.85 + 0.3 * noise(p * 5.0));
        m.add(&at, &[n; 4], &at.map(shade), &tris, stuff);
    }
    for (p, n) in [(a, -along), (b, along)] {
        let at = corners.map(|c| p + c);
        let flat = (at[1] - at[0]).cross(at[2] - at[0]).dot(n) > 0.0;
        m.add(&at, &[n; 4], &[c; 4], &if flat { [[0, 1, 2], [0, 2, 3]] } else { [[0, 2, 1], [0, 3, 2]] }, stuff);
    }
}

fn floor(m: &mut Mesh, line: f32, of: Floor) {
    // Rings from the middle outwards: the way round, drawn in.
    let (rings, n) = (14u32, 144u32);
    let first = m.vertices.len() as u32;
    for r in 0..=rings {
        let k = r as f32 / rings as f32;
        for i in 0..n {
            let (edge, _) = round(i as f32 / n as f32, 0.02);
            let p = edge * k;
            let q = p.abs() - RINK + CORNER;
            let inside = CORNER - q.max(Vec2::ZERO).length() - q.max_element().min(0.0);
            let (color, mat) = match of {
                // No edge and no lanes near; a little tired.
                Floor::Asphalt => ([40.0, 0.0, 0.0, 0.35], mat::COURT),
                _ => ([1.0, 1.0, 1.0, (inside / 4.0).clamp(0.0, 1.0)], mat::ICE),
            };
            let v = Vertex { pos: [p.x, 0.0, p.y], normal: [0.0, 1.0, 0.0], uv: [p.x, p.y], color, mat, aux: line, wind: 0.0, ao: 1.0 };
            m.vertices.push(v);
            if r > 0 {
                let (a, b) = (first + (r - 1) * n + i, first + (r - 1) * n + (i + 1) % n);
                m.indices.extend([a, b, b + n, a, b + n, a + n].iter());
            }
        }
    }
}

/// Chain link over the boards from `t0` to `t1`: wires that slant both ways
/// from a pipe below to one above.
fn fence(m: &mut Mesh, (t0, t1): (f32, f32)) {
    // Old zinc is dull: bright wires this thin would only glitter.
    let zinc = Stuff::Solid { rough: 0.95, coat: 0.0 };
    let at = |t: f32, up: f32, out: f32| {
        let (p, _) = round(t, 0.5 * THICK + out);
        Vec3::new(p.x, HIGH + 0.06 + up * (PANE - 0.06), p.y)
    };
    let long = (t1 - t0) * whole();
    let bend = (long / 0.35).ceil() as usize;
    for up in [0.0, 1.0] {
        for i in 0..bend {
            let t = |i: usize| t0 + (t1 - t0) * i as f32 / bend as f32;
            bar(m, at(t(i), up, 0.0), at(t(i + 1), up, 0.0), Vec3::Y, (0.030, 0.030), Vec3::splat(0.32), zinc);
        }
    }
    // One wire to every seven centimetres, over and under the others.
    let (gap, parts) = (0.07, 4);
    let lean = PANE / whole();
    for k in 0..((long + PANE) / gap) as usize {
        let foot = t0 + k as f32 * gap / whole();
        for way in [-1.0f32, 1.0] {
            let place = |j: usize| {
                let up = j as f32 / parts as f32;
                (if way < 0.0 { foot - lean * up } else { foot - lean * (1.0 - up) }, up)
            };
            for j in 0..parts {
                let ((a, u), (b, w)) = (place(j), place(j + 1));
                if a.min(b) >= t0 && a.max(b) <= t1 {
                    bar(m, at(a, u, 0.0015 * way), at(b, w, 0.0015 * way), Vec3::Y, (0.0035, 0.0035), Vec3::splat(0.24), zinc);
                }
            }
        }
    }
}

/// What is solid, and what is glass.
#[must_use]
pub fn mesh(f: &Field) -> [Mesh; 2] {
    let (mut solid, mut glass) = (Mesh::default(), Mesh::default());
    let wheels = f.floor == Floor::Asphalt;
    floor(&mut solid, f.half.y - 2.6, f.floor);
    let g = 0.5 * GATE / whole();
    let (white, kick, rail, back) = (Vec3::new(0.66, 0.67, 0.66), Vec3::new(0.62, 0.42, 0.035), Vec3::new(0.035, 0.10, 0.30), Vec3::new(0.30, 0.20, 0.105));
    let (kick, rail) = if wheels { (Vec3::new(0.018, 0.17, 0.56), Vec3::new(0.70, 0.17, 0.01)) } else { (kick, rail) };
    let paint = Stuff::Solid { rough: 0.35, coat: 0.6 };
    let foot = -OVER - 0.25;
    let all = (g, 1.0 - g);
    band(&mut solid, all, &[(0.0, -0.02, kick), (-0.006, 0.0, kick), (-0.006, 0.20, kick), (0.0, 0.204, kick)], paint);
    band(&mut solid, all, &[(0.0, 0.20, white), (0.0, HIGH, white)], paint);
    band(&mut solid, all, &[(-0.016, HIGH, rail), (-0.022, HIGH + 0.02, rail), (-0.008, HIGH + 0.045, rail), (THICK + 0.008, HIGH + 0.045, rail), (THICK + 0.022, HIGH + 0.02, rail), (THICK + 0.016, HIGH, rail), (-0.016, HIGH, rail)], paint);
    band(&mut solid, all, &[(THICK, HIGH, back), (THICK, foot, back)], Stuff::Wood);
    // What holds them from outside: a post and a slanting stay at each seam.
    let posts = (whole() / 2.4) as usize;
    for i in 1..posts {
        let (p, n) = round(i as f32 * 2.4 / whole(), THICK + 0.035);
        let (at, n) = (Vec3::new(p.x, 0.0, p.y), Vec3::new(n.x, 0.0, n.y));
        bar(&mut solid, at.with_y(foot), at.with_y(HIGH - 0.03), n, (0.09, 0.07), back, Stuff::Wood);
        bar(&mut solid, at + n * 0.55 + Vec3::Y * (foot + 0.18), at + Vec3::Y * 0.78, n, (0.07, 0.05), back, Stuff::Wood);
        bar(&mut solid, at + Vec3::Y * (foot + 0.20), at + n * 0.62 + Vec3::Y * (foot + 0.20), Vec3::Y, (0.09, 0.06), back, Stuff::Wood);
    }
    // The door stands open, out over the grass.
    let hinge = |s: f32| Vec3::new(RINK.x + THICK, 0.0, s * 0.5 * GATE);
    let door = hinge(1.0) + Vec3::new(0.62, 0.0, 0.82).normalize() * (GATE - 0.06);
    let n = (door - hinge(1.0)).cross(Vec3::Y).normalize();
    for (lo, hi, c, out) in [(0.03, 0.20, kick, 0.056), (0.20, HIGH, white, 0.05), (HIGH, HIGH + 0.045, rail, 0.085)] {
        let mid = Vec3::Y * 0.5 * (lo + hi);
        bar(&mut solid, hinge(1.0) + mid + n * 0.03, door + mid + n * 0.03, Vec3::Y, (out, hi - lo), c, paint);
    }
    // The ramp: planks across, with a bit of air between them.
    for k in 0..9 {
        let (a, b) = (k as f32 / 9.0, (k + 1) as f32 / 9.0);
        let x = |t: f32| RINK.x + 0.02 + RAMP * t;
        let y = -OVER * 0.5 * (a + b) - 0.012;
        let z = 0.5 * GATE - 0.01;
        bar(&mut solid, Vec3::new(0.5 * (x(a) + x(b)), y, -z), Vec3::new(0.5 * (x(a) + x(b)), y, z), Vec3::Y, (RAMP / 9.0 - 0.008, 0.032), back * 1.25, Stuff::Wood);
    }
    // Panes behind the goals, as far as the corners reach.
    let end = (RINK.y - CORNER + 0.35 * CORNER) / whole();
    let wide = (2.0 * (RINK.x - CORNER) + 2.0 * FRAC_PI_2 * CORNER - 0.7 * CORNER) / whole();
    for from in [end, end + 0.5] {
        let n = (wide * whole() / 1.2).round().max(1.0);
        for i in 0..=n as usize {
            let (p, _) = round(from + wide * i as f32 / n, 0.5 * THICK);
            let at = Vec3::new(p.x, HIGH + 0.04, p.y);
            bar(&mut solid, at, at + Vec3::Y * PANE, Vec3::X, (0.035, 0.035), Vec3::splat(0.32), Stuff::Metal { rough: 0.4 });
            if i > 0 && !wheels {
                let c = Vec3::new(0.80, 0.90, 0.88);
                let pane = (from + wide * (i as f32 - 1.0) / n + 0.02 / whole(), from + wide * i as f32 / n - 0.02 / whole());
                let up = HIGH + 0.05;
                band(&mut glass, pane, &[(0.03, up, c), (0.03, up + PANE - 0.05, c), (0.042, up + PANE - 0.05, c), (0.042, up, c)], Stuff::Clear { index: 1.05 });
            }
        }
        if wheels {
            fence(&mut solid, (from, from + wide));
        }
    }
    let to = f.frame();
    [solid, glass].map(|m| {
        let mut out = Mesh::default();
        out.append(&m, to);
        out
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All the way round it is as far from the middle as the field says.
    #[test]
    fn the_way_round_is_the_edge() {
        for i in 0..200 {
            let (p, n) = round(i as f32 / 200.0, 0.0);
            let q = p.abs() - RINK + CORNER;
            let past = q.max(Vec2::ZERO).length() + q.max_element().min(0.0) - CORNER;
            assert!(past.abs() < 1e-3 && n.dot(p) > 0.0, "{i} {p} {past}");
        }
        assert!(round(0.0, 0.0).0.distance(round(1.0, 0.0).0) < 1e-3);
        // Boards look inwards on the side of the ice.
        let mut m = Mesh::default();
        band(&mut m, (0.1, 0.4), &[(0.0, 0.2, Vec3::ONE), (0.0, HIGH, Vec3::ONE)], Stuff::Wood);
        for t in m.indices.chunks_exact(3) {
            let v = [0, 1, 2].map(|k| m.vertices[t[k] as usize]);
            let p = v.map(|v| Vec3::from(v.pos));
            let face = (p[1] - p[0]).cross(p[2] - p[0]);
            if face.length() > 1e-6 {
                assert!(face.normalize().dot(p[0].with_y(0.0).normalize()) < 0.1 && Vec3::from(v[0].normal).dot(face) > 0.0);
            }
        }
        let b = boards();
        assert!((b[0].distance(b[b.len() - 1]) - GATE).abs() < 0.05);
    }
}
