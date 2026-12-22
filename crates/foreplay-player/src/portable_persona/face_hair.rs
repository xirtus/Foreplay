//! Eyebrows and eyelashes for authored-groom characters whose source has
//! none (Tina's GLB carries a scalp groom but no brow or lash geometry, so
//! the close-up showed bare brow ridges and lids).
//!
//! The lid opening is read from the eye edge (tear line) strip: its outer
//! rim is where the lids meet the eyeball. Lash roots bind to the head
//! vertices nearest that rim and brow roots to head triangles above it, so
//! both follow blinks, expressions and skinning through the head positions
//! passed in each frame. Everything is in the groom's source space (metres,
//! +Y up, +Z forward).
//!
//! The shapes follow the procedural face generator's brows and lashes
//! (`foreplay_persona::face_space`): same lash counts, lengths and curl,
//! same brow band (head low and thick, arch two thirds out, thin tail).
//!
//! `FOREPLAY_PERSONA_FACE_HAIR=0` turns it off.

use bevy_math::Vec3;
use foreplay_persona::HairStrand;

/// Angular bins around each opening used to trace the lid rim.
const RIM_BINS: usize = 64;
/// Lash counts per eye (upper, lower) and maximum lengths in metres.
const UPPER_LASHES: usize = 120;
const LOWER_LASHES: usize = 60;
const UPPER_LASH_M: f32 = 0.0105;
const LOWER_LASH_M: f32 = 0.0055;
/// Brow hairs per square metre at the head of the brow (~260 per cm^2
/// before the band's soft edge thins them).
const BROW_DENSITY_PER_M2: f32 = 2.6e6;
/// Relative tints (the groom look's colour multiplies these): brows a bit
/// darker than the scalp hair, lashes much darker.
const BROW_TINT: f32 = 0.38;
const LASH_TINT: f32 = 0.16;

pub(super) fn enabled() -> bool {
    std::env::var("FOREPLAY_PERSONA_FACE_HAIR").as_deref() != Ok("0")
}

#[derive(Debug, Clone)]
struct Opening {
    /// +1 or -1: the side of the face (sign of x).
    side: f32,
    /// Head vertex indices along the upper and lower lid, inner to outer.
    upper: Vec<u32>,
    lower: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
struct BrowRoot {
    tri: [u32; 3],
    bary: [f32; 3],
    side: f32,
    /// 0 at the inner head of the brow, 1 at the tail.
    along: f32,
    length: f32,
    rand: f32,
}

#[derive(Debug, Clone, Default)]
pub(super) struct FaceHair {
    openings: Vec<Opening>,
    brows: Vec<BrowRoot>,
}

impl FaceHair {
    /// `head` and `eye_edge` are source-space positions; `faces` index `head`.
    pub(super) fn new(head: &[Vec3], faces: &[[u32; 3]], eye_edge: &[Vec3]) -> Self {
        let mut openings = Vec::new();
        let mut brows = Vec::new();
        for side in [-1.0_f32, 1.0] {
            let rim: Vec<Vec3> = eye_edge
                .iter()
                .copied()
                .filter(|point| point.x * side > 0.004)
                .collect();
            let Some(opening) = trace_opening(head, &rim, side) else {
                continue;
            };
            brows.extend(brow_roots(head, faces, &opening, side));
            openings.push(opening);
        }
        Self { openings, brows }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.openings.is_empty() && self.brows.is_empty()
    }

    /// Lashes and brows on the current head positions.
    pub(super) fn strands(&self, head: &[Vec3]) -> Vec<HairStrand> {
        let mut out = Vec::new();
        for opening in &self.openings {
            lashes(head, opening, &mut out);
        }
        for (index, root) in self.brows.iter().enumerate() {
            if let Some(strand) = brow_hair(head, root, index as u32) {
                out.push(strand);
            }
        }
        out
    }
}

/// Traces the lid rim (outermost eye edge point per angle around the
/// opening's centre) and binds it to the nearest head vertices.
fn trace_opening(head: &[Vec3], rim: &[Vec3], side: f32) -> Option<Opening> {
    if rim.len() < 16 {
        return None;
    }
    let centre = rim.iter().copied().sum::<Vec3>() / rim.len() as f32;
    let mut best: Vec<Option<(f32, Vec3)>> = vec![None; RIM_BINS];
    for &point in rim {
        let d = point - centre;
        let angle = d.y.atan2(d.x * side);
        let bin = (((angle + std::f32::consts::PI) / std::f32::consts::TAU) * RIM_BINS as f32)
            as usize
            % RIM_BINS;
        let radius = d.x.hypot(d.y);
        if best[bin].is_none_or(|(r, _)| radius > r) {
            best[bin] = Some((radius, point));
        }
    }
    // Only head vertices near the opening are candidates.
    let near: Vec<u32> = head
        .iter()
        .enumerate()
        .filter(|(_, p)| (**p - centre).length() < 0.03)
        .map(|(i, _)| i as u32)
        .collect();
    let mut upper = Vec::new();
    let mut lower = Vec::new();
    for (_, point) in best.into_iter().flatten() {
        let Some(&vertex) = near.iter().min_by(|&&a, &&b| {
            (head[a as usize] - point)
                .length_squared()
                .total_cmp(&(head[b as usize] - point).length_squared())
        }) else {
            continue;
        };
        if (head[vertex as usize] - point).length() > 0.004 {
            continue;
        }
        let list = if point.y >= centre.y {
            &mut upper
        } else {
            &mut lower
        };
        if list.last() != Some(&vertex) && !list.contains(&vertex) {
            list.push(vertex);
        }
    }
    let outward = |v: &u32| head[*v as usize].x * side;
    upper.sort_by(|a, b| outward(a).total_cmp(&outward(b)));
    lower.sort_by(|a, b| outward(a).total_cmp(&outward(b)));
    (upper.len() >= 4 && lower.len() >= 4).then_some(Opening { side, upper, lower })
}

fn polyline(head: &[Vec3], ids: &[u32]) -> (Vec<Vec3>, Vec<f32>) {
    let points: Vec<Vec3> = ids.iter().map(|&i| head[i as usize]).collect();
    let mut cumulative = vec![0.0];
    for pair in points.windows(2) {
        cumulative.push(cumulative.last().copied().unwrap_or(0.0) + (pair[1] - pair[0]).length());
    }
    (points, cumulative)
}

fn sample(points: &[Vec3], cumulative: &[f32], s: f32) -> Vec3 {
    for i in 0..points.len().saturating_sub(1) {
        if s <= cumulative[i + 1] || i + 2 == points.len() {
            let t = ((s - cumulative[i]) / (cumulative[i + 1] - cumulative[i]).max(1e-9))
                .clamp(0.0, 1.0);
            return points[i].lerp(points[i + 1], t);
        }
    }
    points[0]
}

fn lashes(head: &[Vec3], opening: &Opening, out: &mut Vec<HairStrand>) {
    let all: Vec<Vec3> = opening
        .upper
        .iter()
        .chain(&opening.lower)
        .map(|&i| head[i as usize])
        .collect();
    let centre = all.iter().copied().sum::<Vec3>() / all.len().max(1) as f32;
    let side = opening.side;
    for (upper, count, max_len) in [
        (true, UPPER_LASHES, UPPER_LASH_M),
        (false, LOWER_LASHES, LOWER_LASH_M),
    ] {
        let ids = if upper {
            &opening.upper
        } else {
            &opening.lower
        };
        let (points, cumulative) = polyline(head, ids);
        let total = *cumulative.last().unwrap_or(&0.0);
        if total <= 0.0 {
            continue;
        }
        let salt = (side > 0.0) as u32 * 131 + upper as u32 * 17;
        for j in 0..count {
            let r = rand01(0x1a5_4e5 ^ salt, j as u32);
            let t = ((j as f32 + 0.5 + (r - 0.5) * 0.8) / count as f32).clamp(0.0, 1.0);
            // None over the tear duct (the inner sixth above, quarter below);
            // longest middle-outer.
            if t < if upper { 0.16 } else { 0.26 } {
                continue;
            }
            let root = sample(&points, &cumulative, t * total);
            let away = Vec3::new(root.x - centre.x, root.y - centre.y, 0.0).normalize_or(Vec3::Y);
            let vertical = if upper { Vec3::Y } else { -Vec3::Y };
            let profile = (std::f32::consts::PI * ((t - 0.16) / 0.84).clamp(0.0, 1.0))
                .sin()
                .powf(0.6)
                * 0.65
                + 0.35;
            let length = max_len * profile * (0.8 + 0.4 * rand01(0xabc ^ salt, j as u32));
            let lateral = Vec3::X * side * (t - 0.45) * 0.6;
            // Mostly forward first: the lid bulges forward above the margin,
            // and a lash leaving upward would run inside it and surface
            // millimetres higher, floating above the lid.
            let mut direction = (away * 0.2 + Vec3::Z * 1.0 + lateral * 0.3).normalize_or(Vec3::Z);
            let curl = (vertical + lateral * 0.4).normalize_or(vertical);
            let bend = if upper { 0.32 } else { 0.18 };
            let mut point = root + Vec3::Z * 0.0006;
            let mut control_points = Vec::with_capacity(6);
            for _ in 0..6 {
                point += direction * (length / 6.0);
                control_points.push(point);
                direction = (direction + curl * bend).normalize_or(direction);
            }
            let widths = (0..6)
                .map(|k| 0.00008 * (1.0 - 0.75 * k as f32 / 6.0))
                .collect();
            out.push(HairStrand {
                root_pos: root,
                root_normal: Vec3::Z,
                control_points,
                widths,
                tint: Vec3::splat(LASH_TINT),
            });
        }
    }
}

/// Brow band (metres) at parameter `t` (0 inner head .. 1 tail): x and the
/// lower and upper edge heights.
fn brow_band(t: f32, inner_x: f32, outer_x: f32, top_y: f32) -> (f32, f32, f32) {
    let x = inner_x - 0.0025 + t * (outer_x - inner_x + 0.0065);
    let arch = (std::f32::consts::PI * (t / 0.66).min(1.0) * 0.5).sin() * 0.0055
        - smoothstep(0.66, 1.0, t) * 0.0055;
    let centre = top_y + 0.0105 + arch;
    let thick = 0.0078 * (1.0 - t) + 0.0026 * t;
    (x, centre - thick * 0.45, centre + thick * 0.55)
}

fn brow_roots(head: &[Vec3], faces: &[[u32; 3]], opening: &Opening, side: f32) -> Vec<BrowRoot> {
    let lid: Vec<Vec3> = opening
        .upper
        .iter()
        .chain(&opening.lower)
        .map(|&i| head[i as usize])
        .collect();
    let inner_x = lid.iter().map(|p| p.x * side).fold(f32::MAX, f32::min);
    let outer_x = lid.iter().map(|p| p.x * side).fold(f32::MIN, f32::max);
    let top_y = opening
        .upper
        .iter()
        .map(|&i| head[i as usize].y)
        .fold(f32::MIN, f32::max);
    let front_z = lid.iter().map(|p| p.z).fold(f32::MIN, f32::max) - 0.012;
    let seed = if side > 0.0 { 0xb20_0001 } else { 0xb20_0002 };
    let mut out = Vec::new();
    for (index, face) in faces.iter().enumerate() {
        let [a, b, c] = face.map(|i| head[i as usize]);
        let m = (a + b + c) / 3.0;
        if m.x * side < inner_x - 0.006
            || m.x * side > outer_x + 0.009
            || m.y < top_y
            || m.y > top_y + 0.03
            || m.z < front_z
        {
            continue;
        }
        let cross = (b - a).cross(c - a);
        if cross.normalize_or_zero().z < 0.2 {
            continue;
        }
        let expect = 0.5 * cross.length() * BROW_DENSITY_PER_M2;
        let index = index as u32;
        let mut n = expect.floor() as u32;
        if rand01(seed, index) < expect.fract() {
            n += 1;
        }
        for h in 0..n {
            let key = index.wrapping_mul(64).wrapping_add(h);
            let (mut u, mut v) = (rand01(seed ^ 0x1234, key), rand01(seed ^ 0x8765, key));
            if u + v > 1.0 {
                (u, v) = (1.0 - u, 1.0 - v);
            }
            let bary = [1.0 - u - v, u, v];
            let p = a * bary[0] + b * bary[1] + c * bary[2];
            let t = (p.x * side - (inner_x - 0.0025)) / (outer_x - inner_x + 0.0065);
            if !(0.0..=1.0).contains(&t) {
                continue;
            }
            let (_, lo, hi) = brow_band(t, inner_x, outer_x, top_y);
            let edge = smoothstep(lo - 0.0012, lo + 0.0012, p.y)
                * smoothstep(hi + 0.0012, hi - 0.0012, p.y);
            // Thinner at the edges and toward the tail: soft brow edges.
            if rand01(seed ^ 0x777, key) > edge * (1.0 - 0.35 * t) {
                continue;
            }
            out.push(BrowRoot {
                tri: *face,
                bary,
                side,
                along: t,
                length: 0.0055 + 0.002 * (1.0 - t) + 0.0015 * rand01(seed ^ 0x99, key),
                rand: rand01(seed ^ 0x4242, key),
            });
        }
    }
    out
}

fn brow_hair(head: &[Vec3], root: &BrowRoot, index: u32) -> Option<HairStrand> {
    let [a, b, c] = root.tri.map(|i| head[i as usize]);
    let p = a * root.bary[0] + b * root.bary[1] + c * root.bary[2];
    let n = (b - a).cross(c - a).normalize_or_zero();
    if n == Vec3::ZERO {
        return None;
    }
    let n = if n.z < 0.0 { -n } else { n };
    // The inner head points up and a little out; body and tail lie lateral
    // and down.
    let t = root.along;
    let up = (1.0 - smoothstep(0.05, 0.3, t)) * 0.45 + 0.15 - smoothstep(0.6, 1.0, t) * 0.45;
    let jitter = (rand01(0x51, index) - 0.5) * 0.5;
    let wanted = Vec3::new(root.side * (1.0 - up.abs() * 0.6), up + jitter * 0.4, 0.0);
    let tangent = wanted.reject_from(n).normalize_or(Vec3::X * root.side);
    // Lift less at the inner head, where upward hairs read as spikes.
    let lift = 0.04 + 0.06 * smoothstep(0.0, 0.3, t);
    let mut direction = (tangent + n * lift).normalize_or(tangent);
    let mut point = p + n * 0.00005;
    let mut control_points = Vec::with_capacity(4);
    for _ in 0..4 {
        point += direction * (root.length / 4.0);
        control_points.push(point);
        // Lie back down onto the skin.
        direction = (direction - n * 0.12).normalize_or(direction);
    }
    let width = 0.00006 * (0.85 + 0.3 * root.rand);
    Some(HairStrand {
        root_pos: p,
        root_normal: n,
        widths: (0..4)
            .map(|k| width * (1.0 - 0.6 * k as f32 / 4.0))
            .collect(),
        control_points,
        tint: Vec3::splat(BROW_TINT),
    })
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Deterministic hash in [0, 1): same hairs every frame.
fn rand01(seed: u32, index: u32) -> f32 {
    let mut h = seed ^ index.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat face (z = 0.05) with two eye openings and their tear-line rims.
    fn flat_face() -> (Vec<Vec3>, Vec<[u32; 3]>, Vec<Vec3>) {
        let (nx, ny) = (121, 121);
        let mut head = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                head.push(Vec3::new(
                    -0.06 + 0.12 * i as f32 / (nx - 1) as f32,
                    1.54 + 0.08 * j as f32 / (ny - 1) as f32,
                    0.05,
                ));
            }
        }
        let mut faces = Vec::new();
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let v = (j * nx + i) as u32;
                let n = nx as u32;
                faces.push([v, v + 1, v + n + 1]);
                faces.push([v, v + n + 1, v + n]);
            }
        }
        let mut rim = Vec::new();
        for side in [-1.0_f32, 1.0] {
            for k in 0..200 {
                let a = k as f32 / 200.0 * std::f32::consts::TAU;
                for r in [0.9, 1.0] {
                    rim.push(Vec3::new(
                        side * 0.031 + 0.014 * r * a.cos(),
                        1.575 + 0.006 * r * a.sin(),
                        0.05,
                    ));
                }
            }
        }
        (head, faces, rim)
    }

    #[test]
    fn grows_lashes_on_both_lids_and_brows_above_each_eye() {
        let (head, faces, rim) = flat_face();
        let hair = FaceHair::new(&head, &faces, &rim);
        assert_eq!(hair.openings.len(), 2);
        let strands = hair.strands(&head);
        let lashes: Vec<_> = strands.iter().filter(|s| s.tint.x == LASH_TINT).collect();
        let brows: Vec<_> = strands.iter().filter(|s| s.tint.x == BROW_TINT).collect();
        // 120 + 60 per eye minus the inner sixth.
        assert!(
            (260..=330).contains(&lashes.len()),
            "lashes {}",
            lashes.len()
        );
        assert!(brows.len() > 300, "brows {}", brows.len());
        assert!(
            brows
                .iter()
                .all(|s| s.root_pos.y > 1.581 && s.root_pos.y < 1.61)
        );
        for side in [-1.0_f32, 1.0] {
            assert!(brows.iter().any(|s| s.root_pos.x * side > 0.02));
        }
        // Lashes point forward, out of the face.
        assert!(
            lashes
                .iter()
                .all(|s| s.control_points[5].z > s.root_pos.z + 0.001)
        );
    }

    #[test]
    fn follows_the_head_positions_it_is_given() {
        let (head, faces, rim) = flat_face();
        let hair = FaceHair::new(&head, &faces, &rim);
        let raised: Vec<Vec3> = head.iter().map(|p| *p + Vec3::Y * 0.01).collect();
        let (a, b) = (hair.strands(&head), hair.strands(&raised));
        assert_eq!(a.len(), b.len());
        assert!(
            a.iter()
                .zip(&b)
                .all(|(a, b)| (b.root_pos - a.root_pos - Vec3::Y * 0.01).length() < 1e-5)
        );
    }
}
