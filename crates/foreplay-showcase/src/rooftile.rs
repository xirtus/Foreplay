//! Modelled clay barrel roofs near the camera.
//!
//! Every tiled roof face the house builders emit (`town::roof_face`) is
//! recorded while a collector is active. Each face is then laid with real
//! tile geometry: rows of pan (channel) and cap tiles, each tile lapping the
//! course below, with per-tile tone, height and slip jitter, broken (short,
//! jagged) and missing tiles, and moss weight per tile. The courses are
//! instanced segments (1, 2 or 4 tile pairs, a few variants each) with
//! `_near` names: the renderer draws them only within ~45 m, and the
//! `CLAY_TILE` material fades them out over 32 - 42 m into the shaded roof
//! plane underneath, which carries on to the horizon.

use crate::mesh::{mat, Instance, InstancedSet, Mesh, Paint, Rng};
use bevy_math::{Vec2, Vec3};
use std::cell::RefCell;
use std::f32::consts::PI;

/// Tile pair (pan + cap) width along the eave, and the course exposure up the slope.
pub const PAIR_W: f32 = 0.42;
pub const COURSE: f32 = 0.34;

/// One tiled roof face: top polygon (planar), roof tint.
#[derive(Clone, Debug)]
pub struct RoofFace {
    pub pts: Vec<Vec3>,
    pub tint: [f32; 3],
}

thread_local! {
    static FACES: RefCell<Option<Vec<RoofFace>>> = const { RefCell::new(None) };
}

/// Record a tiled face (no-op unless a collector is running on this thread).
pub fn record(pts: &[Vec3], tint: [f32; 3]) {
    FACES.with(|f| {
        if let Some(v) = f.borrow_mut().as_mut() {
            v.push(RoofFace { pts: pts.to_vec(), tint });
        }
    });
}

/// Run `f` with a collector active and return the faces it recorded.
pub fn collect<R>(f: impl FnOnce() -> R) -> (R, Vec<RoofFace>) {
    let prev = FACES.with(|c| c.borrow_mut().replace(Vec::new()));
    let r = f();
    let got = FACES.with(|c| {
        let mut b = c.borrow_mut();
        let got = b.take().unwrap_or_default();
        *b = prev;
        got
    });
    (r, got)
}

/// Prototype variants per segment length (pairs).
const LENS: [usize; 3] = [4, 2, 1];
const VARIANTS: [usize; 3] = [4, 3, 3];

/// Course segment of `pairs` pan + cap pairs. Local frame: x along the eave
/// (0 .. pairs * PAIR_W), y off the roof plane, z down the slope (the lower
/// end of the course at z = 0, tiles reach up to z = -0.44).
fn segment(pairs: usize, seed: u64) -> Mesh {
    let mut rng = Rng::new(seed);
    let mut m = Mesh::new();
    let len = 0.45;
    // clay tones: pale fired, orange, deep red-brown, the odd old greyed tile
    let clays: [[f32; 3]; 5] = [[0.62, 0.30, 0.16], [0.70, 0.38, 0.20], [0.52, 0.22, 0.11], [0.66, 0.42, 0.28], [0.46, 0.33, 0.24]];
    for i in 0..pairs {
        let x0 = i as f32 * PAIR_W;
        // pan centred in the pair, cap over the joint at x0
        for (k, cap) in [(0, false), (1, true)] {
            let _ = k;
            let r = rng.f();
            if r < 0.035 {
                continue; // missing tile
            }
            let broken = r < 0.11;
            let mut tone = *rng.pick(&clays);
            if rng.f() < 0.12 {
                tone = clays[4];
            }
            let kk = rng.range(0.85, 1.12);
            let col = [tone[0] * kk, tone[1] * kk, tone[2] * kk];
            let slip = if rng.f() < 0.08 { rng.range(0.03, 0.08) } else { rng.range(-0.01, 0.015) };
            let twist = rng.range(-0.035, 0.035);
            let moss = (rng.f() * rng.f()).clamp(0.0, 1.0);
            let l = if broken { len * rng.range(0.45, 0.8) } else { len * rng.range(0.97, 1.03) };
            let (cx, hw, h, base_y) = if cap { (x0 + rng.range(-0.01, 0.01), 0.085, 0.075, 0.045) } else { (x0 + PAIR_W * 0.5 + rng.range(-0.012, 0.012), 0.145, -0.035, 0.008) };
            tile(&mut m, cx, hw, h, base_y, l, slip, twist, col, moss, broken, &mut rng);
        }
    }
    m
}

/// One barrel tile: an arc of half width `hw` (h > 0: convex cap, h < 0:
/// concave pan) from z = slip (lower end, lifted by the lap) to z = slip - l.
#[allow(clippy::too_many_arguments)]
fn tile(m: &mut Mesh, cx: f32, hw: f32, h: f32, base_y: f32, l: f32, slip: f32, twist: f32, col: [f32; 3], moss: f32, broken: bool, rng: &mut Rng) {
    let segs = 4usize;
    let lift = 0.032; // the lower end rides on the tile below
    let taper = if h > 0.0 { 0.86 } else { 0.9 };
    let pa = Paint::new(mat::CLAY_TILE, col).aux(moss);
    // jagged far edge on broken tiles (they break at the lower end: we see the
    // short tile with its broken upper part hidden; show a ragged lower lip)
    let jag: Vec<f32> = (0..=segs).map(|_| if broken { rng.range(0.0, 0.06) } else { 0.0 }).collect();
    let prof = |j: usize, at_low: bool| -> (Vec3, Vec3) {
        let a = PI * j as f32 / segs as f32;
        let w = if at_low { hw } else { hw * taper };
        let x = -a.cos() * w;
        let y = a.sin() * h;
        let n = Vec3::new(-a.cos() * h.signum() * (h.abs() / w), a.sin().max(0.0) * 1.0 + 0.15, 0.0);
        let n = if h > 0.0 { Vec3::new(-a.cos(), a.sin(), 0.0) } else { Vec3::new(a.cos() * 0.6, 1.0, 0.0) }.lerp(n, 0.0);
        (Vec3::new(cx + x + twist * if at_low { 0.0 } else { 1.0 }, base_y + y, 0.0), n.normalize())
    };
    let base = m.vertices.len() as u32;
    for j in 0..=segs {
        let (p0, n0) = prof(j, true);
        let (p1, n1) = prof(j, false);
        let z0 = slip - jag[j];
        let z1 = slip - l;
        let a0 = 0.62 + 0.38 * if h > 0.0 { 1.0 } else { (PI * j as f32 / segs as f32).sin() * -1.0 + 1.0 };
        let mut q = pa;
        q.ao = a0.min(1.0);
        m.vertex(p0 + Vec3::new(0.0, lift, z0), n0, Vec2::new(j as f32 / segs as f32, 0.0), &q);
        q.ao = (a0 * 0.8).min(1.0);
        m.vertex(p1 + Vec3::new(0.0, 0.0, z1), n1, Vec2::new(j as f32 / segs as f32, l), &q);
    }
    for j in 0..segs as u32 {
        let a = base + j * 2;
        // outward (up) facing: lower end row at +z
        m.quad_idx(a, a + 2, a + 3, a + 1);
    }
    // thickness at the lower end: a lip strip facing down the slope
    let t = 0.014;
    let lb = m.vertices.len() as u32;
    for j in 0..=segs {
        let (p0, _) = prof(j, true);
        let z0 = slip - jag[j];
        let mut q = pa;
        q.ao = 0.55;
        let o = p0 + Vec3::new(0.0, lift, z0);
        m.vertex(o, Vec3::Z, Vec2::new(j as f32 / segs as f32, 0.0), &q);
        m.vertex(o - Vec3::Y * t, Vec3::Z, Vec2::new(j as f32 / segs as f32, t), &q);
    }
    for j in 0..segs as u32 {
        let a = lb + j * 2;
        m.quad_idx(a + 1, a + 3, a + 2, a);
    }
}

/// Plane frame of a face: (horizontal along-eave h, up-slope s, normal n).
fn frame(pts: &[Vec3]) -> Option<(Vec3, Vec3, Vec3)> {
    let mut n = Vec3::ZERO;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        n += a.cross(b);
    }
    let n = n.normalize_or_zero();
    if n.y < 0.2 || n.y > 0.995 {
        return None;
    }
    let h = Vec3::Y.cross(n).normalize_or_zero();
    let mut s = n.cross(h).normalize_or_zero();
    if s.y < 0.0 {
        s = -s;
    }
    Some((h, s, n))
}

/// Interval of u covered by the polygon (in plane coords) along the line v.
fn span_at(poly: &[Vec2], v: f32) -> Option<(f32, f32)> {
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for i in 0..poly.len() {
        let a = poly[i];
        let b = poly[(i + 1) % poly.len()];
        if (a.y - v) * (b.y - v) <= 0.0 && (a.y - b.y).abs() > 1e-6 {
            let t = (v - a.y) / (b.y - a.y);
            let u = a.x + (b.x - a.x) * t;
            lo = lo.min(u);
            hi = hi.max(u);
        }
    }
    (hi > lo).then_some((lo, hi))
}

/// Lay modelled tiles on every recorded face: one instanced set per prototype.
pub fn tile_sets(faces: &[RoofFace]) -> Vec<InstancedSet> {
    let mut buckets: Vec<Vec<Instance>> = vec![Vec::new(); VARIANTS.iter().sum()];
    let offs = [0usize, VARIANTS[0], VARIANTS[0] + VARIANTS[1]];
    let mut rng = Rng::new(0x7_11E5);
    for f in faces {
        let Some((h, s, n)) = frame(&f.pts) else { continue };
        let o = f.pts[0];
        let poly: Vec<Vec2> = f.pts.iter().map(|p| Vec2::new((*p - o).dot(h), (*p - o).dot(s))).collect();
        let vmin = poly.iter().map(|p| p.y).fold(f32::MAX, f32::min);
        let vmax = poly.iter().map(|p| p.y).fold(f32::MIN, f32::max);
        // instance orientation: local x -> h, y -> n, z -> -s (down the slope)
        let yaw = h.z.atan2(h.x) * -1.0;
        let zq = bevy_math::Quat::from_rotation_y(yaw) * Vec3::Z;
        let pitch = n.dot(zq).atan2(n.y);
        let mut v = vmin;
        let mut row = 0usize;
        while v + COURSE * 0.6 < vmax {
            // tiles of this course occupy [v, v + 0.44] up the slope
            let (Some(a), Some(b)) = (span_at(&poly, v + 0.04), span_at(&poly, (v + 0.40).min(vmax - 0.02))) else {
                v += COURSE;
                row += 1;
                continue;
            };
            let (u0, u1) = (a.0.max(b.0) + 0.03, a.1.min(b.1) - 0.03);
            let span = u1 - u0;
            if span > PAIR_W * 0.8 {
                // greedy fill with 4 / 2 / 1 pair segments, then stretch to fit
                let pairs_f = span / PAIR_W;
                let pairs = pairs_f.round().max(1.0) as usize;
                let sx = span / (pairs as f32 * PAIR_W);
                // stagger the starting segment length per row so joints don't line up
                let mut left = pairs;
                let mut u = u0;
                let mut first = true;
                while left > 0 {
                    let mut k = if left >= 4 { 0 } else if left >= 2 { 1 } else { 2 };
                    if first && left >= 3 && row % 2 == 1 {
                        k = 1;
                    }
                    first = false;
                    let np = LENS[k];
                    let var = (rng.next_u64() % VARIANTS[k] as u64) as usize;
                    let p = o + h * u + s * v + n * 0.012;
                    let mut inst = Instance::new(p, yaw, 1.0);
                    inst.scale = Vec3::new(sx, 1.0, 1.0);
                    inst.tilt = Vec2::new(pitch, 0.0);
                    let kk = rng.range(0.93, 1.07);
                    inst.tint = [f.tint[0] * kk, f.tint[1] * kk, f.tint[2] * kk];
                    inst.phase = rng.f();
                    buckets[offs[k] + var].push(inst);
                    u += np as f32 * PAIR_W * sx;
                    left -= np;
                }
            }
            v += COURSE;
            row += 1;
        }
    }
    let mut out = Vec::new();
    for (k, &np) in LENS.iter().enumerate() {
        for var in 0..VARIANTS[k] {
            let inst = std::mem::take(&mut buckets[offs[k] + var]);
            if inst.is_empty() {
                continue;
            }
            out.push(InstancedSet { name: format!("rooftile_{np}p_{var}_near"), mesh: segment(np, 0x7A1E ^ (np as u64 * 131 + var as u64 * 7)), instances: inst, casts_shadow: true, ..InstancedSet::default() });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiles_cover_a_gable_face_and_stay_on_it() {
        // 6 m eave, 4 m slope rising 1.7 m, ridge along x
        let face = vec![Vec3::new(0.0, 5.0, 4.0), Vec3::new(6.0, 5.0, 4.0), Vec3::new(6.0, 6.7, 0.3), Vec3::new(0.0, 6.7, 0.3)];
        let ((), faces) = collect(|| record(&face, [1.0; 3]));
        assert_eq!(faces.len(), 1);
        let sets = tile_sets(&faces);
        let n: usize = sets.iter().map(|s| s.instances.len()).sum();
        assert!(n >= 10, "segments {n}");
        let (h, s, nn) = frame(&face).unwrap();
        for set in &sets {
            assert!(set.name.ends_with("_near"));
            for i in &set.instances {
                let m = i.matrix();
                // local x runs along the eave, y off the plane, z down-slope
                assert!((m.transform_vector3(Vec3::X).normalize() - h).length() < 1e-3);
                assert!((m.transform_vector3(Vec3::Y).normalize() - nn).length() < 1e-3);
                assert!((m.transform_vector3(Vec3::Z).normalize() + s).length() < 1e-3);
                for v in &set.mesh.vertices {
                    let p = m.transform_point3(Vec3::from(v.pos));
                    let d = (p - face[0]).dot(nn);
                    assert!((-0.03..0.17).contains(&d), "tile off the plane by {d}");
                    let u = (p - face[0]).dot(h);
                    assert!((-0.25..6.25).contains(&u), "tile past the verge {u}");
                }
            }
        }
        // no collector: nothing recorded
        record(&face, [1.0; 3]);
        let ((), none) = collect(|| ());
        assert!(none.is_empty());
    }
}
