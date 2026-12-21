//! The imported cards describe lock shape and pigment. Bake rounded locks of
//! followers for the native portrait renderer, with motion evaluated per guide.

use std::f32::consts::TAU;

use bevy_math::{Vec2, Vec3, Vec4};
use foreplay_persona::HairStrand;
use foreplay_render::persona_hair_gpu::{GroomFollowerGpu, GroomGuideRowGpu, PersonaGroomGpu};

use super::{
    PreviewMesh, card_rows,
    groom_authoring::{GroomRoots, GuideId, PrimitiveId},
    scalp::temple_backing,
};

mod motion;
pub(super) use motion::TurnRig;

pub(super) const SEGMENT_BUDGET: usize = 205_000;
const GOLDEN_ANGLE: f32 = 2.399_963_1;
type Albedo<'a> = Option<(&'a [u8], u32, u32)>;

#[derive(Default)]
pub(super) struct GeneratedGroom {
    pub(super) volume_guides: Vec<HairStrand>,
    pub(super) guide_count: usize,
    pub(super) backing_colors: Vec<[f32; 4]>,
    pub(super) bangs: usize,
    pub(super) fringe_followers: usize,
    pub(super) contacts: usize,
}

struct CrownPigment {
    eye: Vec3,
    span: f32,
}

impl CrownPigment {
    fn smooth(low: f32, high: f32, value: f32) -> f32 {
        let t = ((value - low) / (high - low)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// Overlapping locks in the same part of the crown share this gradient.
    /// The depth follows the rounded head in the rest pose. The strand-local
    /// falloff lets blonde hairs thread into dark roots at different points.
    fn root_strength(&self, point: Vec3, arc_m: f32) -> f32 {
        let p = (point - self.eye) / self.span;
        let side = p.x.abs().min(1.2);
        let back = (p.z + 0.53).abs().min(0.9);
        let head_depth = p.y - 0.14 * side * side - 0.21 * back * back;
        let field = Self::smooth(0.53, 1.45, head_depth);
        let local = 1.0 - Self::smooth(0.006, 0.074, arc_m);
        let part = 1.0 - Self::smooth(0.14, 0.74, side);
        field * (0.71 + 0.29 * local) * (0.20 + 0.80 * part)
    }

    fn gain(&self, point: Vec3, arc_m: f32, source_luma: f32) -> f32 {
        let root = self.root_strength(point, arc_m);
        let light_variation = (source_luma - 0.33).clamp(-0.3, 0.4) * 0.09;
        (1.0 - 0.72 * root + light_variation * root.sqrt()).clamp(0.23, 1.02)
    }

    fn backing(&self, point: Vec3, arc_m: f32, source: [f32; 4], amount: f32) -> [f32; 4] {
        let blend = Self::smooth(0.40, 0.83, (point.y - self.eye.y) / self.span);
        let source_rgb = Vec3::new(source[0], source[1], source[2]);
        let luma = source_rgb.dot(Vec3::new(0.21, 0.72, 0.07));
        let color = Vec3::new(0.73, 0.68, 0.61) * self.gain(point, arc_m, luma);
        source_rgb
            .lerp(color, 0.89 * blend)
            .extend(source[3] * amount)
            .to_array()
    }
}

#[derive(Clone, Copy)]
struct GuideRow {
    center: Vec3,
    half_width: Vec3,
    normal: Vec3,
    uv: [Vec2; 2],
    color: [Vec4; 2],
}

impl GuideRow {
    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            center: self.center.lerp(other.center, t),
            half_width: self.half_width.lerp(other.half_width, t),
            normal: self.normal.lerp(other.normal, t).normalize_or(self.normal),
            uv: std::array::from_fn(|i| self.uv[i].lerp(other.uv[i], t)),
            color: std::array::from_fn(|i| self.color[i].lerp(other.color[i], t)),
        }
    }
}

struct Guide {
    id: usize,
    rows: Vec<GuideRow>,
    length: f32,
    follower_count: usize,
}

fn sample_run(mesh: &PreviewMesh, id: usize, indices: &[[usize; 2]]) -> Guide {
    let rows = indices
        .iter()
        .map(|&[a, b]| GuideRow {
            center: mesh.positions[a].lerp(mesh.positions[b], 0.5),
            half_width: (mesh.positions[b] - mesh.positions[a]) * 0.5,
            normal: (mesh.normals[a] + mesh.normals[b]).normalize_or(Vec3::Z),
            uv: [mesh.uvs[a], mesh.uvs[b]],
            color: [a, b].map(|i| {
                mesh.colors
                    .get(i)
                    .copied()
                    .map_or(Vec4::ONE, Vec4::from_array)
            }),
        })
        .collect::<Vec<_>>();
    let mut stations = Vec::with_capacity(rows.len());
    stations.push(0.0);
    for pair in rows.windows(2) {
        stations.push(stations.last().unwrap() + pair[0].center.distance(pair[1].center));
    }
    let length = stations[stations.len() - 1];
    let sample_count = ((length / 0.009).ceil() as usize).clamp(9, 22);
    let half_width =
        rows.iter().map(|row| row.half_width.length()).sum::<f32>() / rows.len() as f32;
    let follower_count = ((half_width * 1_350.0).ceil() as usize).clamp(8, 29);
    let rows = (0..sample_count)
        .map(|i| {
            let station = length * i as f32 / (sample_count - 1) as f32;
            let high = stations
                .partition_point(|&s| s <= station)
                .clamp(1, stations.len() - 1);
            let low = high - 1;
            let t = (station - stations[low]) / (stations[high] - stations[low]).max(1e-6);
            rows[low].lerp(rows[high], t)
        })
        .collect();
    Guide {
        id,
        rows,
        length,
        follower_count,
    }
}

fn texture(albedo: Albedo<'_>, uv: Vec2) -> Vec4 {
    let Some((bytes, width, height)) = albedo else {
        return Vec4::ONE;
    };
    if width == 0 || height == 0 {
        return Vec4::ONE;
    }
    let x = (uv.x.clamp(0.0, 1.0) * (width - 1) as f32).round() as u32;
    let y = (uv.y.clamp(0.0, 1.0) * (height - 1) as f32).round() as u32;
    let offset = (y as usize * width as usize + x as usize) * 4;
    let Some(pixel) = bytes.get(offset..offset + 4) else {
        return Vec4::ONE;
    };
    Vec4::new(
        (pixel[0] as f32 / 255.0).powf(2.2),
        (pixel[1] as f32 / 255.0).powf(2.2),
        (pixel[2] as f32 / 255.0).powf(2.2),
        pixel[3] as f32 / 255.0,
    )
}

fn jitter(id: usize, follower: usize) -> f32 {
    let mut h = (id as u32).wrapping_mul(0x9e37_79b9) ^ (follower as u32).wrapping_mul(0x85eb_ca6b);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb_352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846c_a68b);
    (h >> 8) as f32 / 16_777_216.0
}

fn sample_pigment(row: GuideRow, w: f32, albedo: Albedo<'_>) -> Vec4 {
    row.color[0].lerp(row.color[1], w) * texture(albedo, row.uv[0].lerp(row.uv[1], w))
}

fn follower(
    guide: &Guide,
    index: usize,
    count: usize,
    start: [u32; 2],
    albedo: Albedo<'_>,
    bang_tip: Option<f32>,
) -> GroomFollowerGpu {
    let noise = jitter(guide.id, index);
    let angle = index as f32 * GOLDEN_ANGLE + jitter(guide.id, count) * TAU;
    let disk_radius = ((index as f32 + 0.5) / count as f32).sqrt();
    let mut disk = Vec2::new(angle.cos(), angle.sin()) * disk_radius;
    let flyaway = index % 13 == 0;
    let mut short_fringe = false;
    let tip = bang_tip.map_or_else(
        || if flyaway { 1.0 } else { 0.89 + 0.11 * noise },
        |end| {
            short_fringe = !flyaway && index % 4 == 1;
            disk.y *= 1.42;
            let length = if short_fringe {
                0.73 + 0.16 * noise
            } else {
                0.90 + 0.15 * noise
            };
            (end * length + if flyaway { 0.04 } else { 0.0 }).min(1.0)
        },
    );
    let radius = if flyaway {
        0.000125
    } else if bang_tip.is_some() {
        0.00038 + 0.00022 * noise
    } else {
        0.00030 + 0.00021 * noise
    };
    let w = 0.5 + 0.5 * disk.x;
    let mut color = Vec3::ZERO;
    let mut pigment_weight = 0.0;
    for u in [0.29_f32, 0.48, 0.67, 0.82] {
        let pigment = sample_pigment(
            guide.rows[(u * (guide.rows.len() - 1) as f32).round() as usize],
            w,
            albedo,
        );
        let weight = pigment.w + 0.03;
        color += pigment.truncate() * weight;
        pigment_weight += weight;
    }
    let tint = (color / pigment_weight).clamp(Vec3::splat(0.015), Vec3::ONE);
    let tint = Vec3::new(tint.x.sqrt(), tint.y.sqrt(), tint.z.sqrt());
    let luma = tint.dot(Vec3::new(0.21, 0.72, 0.07));
    let pearl = Vec3::splat((luma * 1.38 + 0.13).min(0.96));
    let tint = tint.lerp(pearl, 0.58) * (0.91 + 0.09 * noise);
    let tint = if short_fringe { tint * 0.92 } else { tint };
    GroomFollowerGpu {
        span: [
            start[0],
            guide.rows.len() as u32,
            start[1],
            u32::from(flyaway),
        ],
        shape: [disk.x, disk.y, angle, tip],
        tint_radius: tint.extend(radius).to_array(),
    }
}

fn fringe(guide: &Guide, eye: Vec3) -> bool {
    let tip = guide.rows[guide.rows.len() - 1].center - eye;
    let mid = guide.rows[guide.rows.len() / 2].center - eye;
    let root = guide.rows[0].center - eye;
    tip.x.abs() < 0.088
        && tip.z > -0.011
        && tip.y > -0.046
        && mid.z > -0.028
        && root.y > 0.022
        && guide.length < 0.24
}

fn fringe_end(guide: &Guide, eye: Vec3) -> f32 {
    let brow = eye.y + 0.019;
    let spans = (guide.rows.len() - 1) as f32;
    guide
        .rows
        .windows(2)
        .enumerate()
        .find_map(|(i, rows)| {
            let [a, b] = [rows[0].center.y, rows[1].center.y];
            (a >= brow && b < brow).then(|| (i as f32 + (a - brow) / (a - b)) / spans)
        })
        .unwrap_or(1.0)
        .clamp(0.54, 1.0)
}

fn backing_profile(u: f32, height: f32, bang: bool) -> f32 {
    let crown_window = ((height - 0.035) / 0.033).clamp(0.0, 1.0);
    let near_root = (1.0 - ((u - 0.02) / 0.37).clamp(0.0, 1.0)).powf(1.1);
    let bang_mass = if bang { 1.0 - 0.46 * u.powi(4) } else { 0.0 };
    bang_mass.max(1.05 * crown_window * near_root).min(1.0)
}

pub(super) fn generate(
    mesh: &PreviewMesh,
    albedo: Albedo<'_>,
    (eye, eye_span): (Vec3, f32),
    rig: Option<&TurnRig>,
    frame: Option<u16>,
    packet: &mut PersonaGroomGpu,
    source: PrimitiveId,
    roots: &mut GroomRoots,
) -> GeneratedGroom {
    let mut baked = GeneratedGroom {
        backing_colors: vec![[1.0, 1.0, 1.0, 0.0]; mesh.positions.len()],
        ..Default::default()
    };
    let crown = CrownPigment {
        eye,
        span: eye_span,
    };
    let mut guides: Vec<_> = card_rows(mesh)
        .into_iter()
        .map(|(id, rows)| {
            let mut guide = sample_run(mesh, id, &rows);
            let bang = fringe(&guide, eye);
            if bang {
                guide.follower_count = guide.follower_count.saturating_mul(2).min(42);
            }
            guide.follower_count = (guide.follower_count as f32 * roots.density(bang))
                .round()
                .max(1.0) as usize;
            (guide, rows, bang)
        })
        .collect();

    let base_cost: usize = guides.iter().map(|(g, _, _)| g.rows.len() - 1).sum();
    let full_cost: usize = guides
        .iter()
        .map(|(g, _, _)| (g.rows.len() - 1) * g.follower_count)
        .sum();
    let mut segment_offset = packet.segment_count();
    let limit = SEGMENT_BUDGET.saturating_sub(segment_offset);
    let density = (limit.saturating_sub(base_cost) as f32 / full_cost.max(1) as f32).min(1.0);
    if guides.is_empty() || density < 0.12 {
        return baked;
    }

    // Keep the existing allocation for the rest of the groom. Use its spare
    // segment budget to add a second layer only to the fringe.
    let counts: Vec<_> = guides
        .iter()
        .map(|(g, _, bang)| {
            let base = ((g.follower_count as f32 * density).floor() as usize).max(1);
            let extra = if *bang { base * 3 / 4 } else { 0 };
            (base, extra)
        })
        .collect();
    let (base_segments, extra_segments) =
        guides
            .iter()
            .zip(&counts)
            .fold((0, 0), |(base, extra), ((g, _, _), (count, fill))| {
                let spans = g.rows.len() - 1;
                (base + spans * count, extra + spans * fill)
            });
    let fringe_scale =
        (limit.saturating_sub(base_segments) as f32 / extra_segments.max(1) as f32).min(1.0);

    for ((guide, indices, bang), (base, extra)) in guides.iter_mut().zip(counts) {
        let bang = *bang;
        let bang_tip = bang.then(|| fringe_end(guide, eye));
        for (i, &[a, b]) in indices.iter().enumerate() {
            let u = i as f32 / (indices.len() - 1) as f32;
            let center = mesh.positions[a].lerp(mesh.positions[b], 0.5);
            let trim = bang_tip.map_or(1.0, |end| (1.0 - (u - end + 0.01) * 8.0).clamp(0.0, 1.0));
            let mut amount = backing_profile(u, center.y - eye.y, bang) * trim;
            if !bang {
                amount = amount.max(temple_backing(center, eye, u));
            }
            for vertex in [a, b] {
                let source = mesh.colors.get(vertex).copied().unwrap_or([1.0; 4]);
                baked.backing_colors[vertex] =
                    crown.backing(mesh.positions[vertex], u * guide.length, source, amount);
            }
        }
        let pigment: Vec<_> = guide
            .rows
            .iter()
            .enumerate()
            .map(|(i, &row)| {
                let source = [0.24, 0.50, 0.76]
                    .into_iter()
                    .map(|w| sample_pigment(row, w, albedo))
                    .sum::<Vec4>()
                    / 3.0;
                let luma = source.truncate().dot(Vec3::new(0.21, 0.72, 0.07));
                let arc = guide.length * i as f32 / (guide.rows.len() - 1) as f32;
                let fade = 1.0 - CrownPigment::smooth(0.0, 0.036, arc);
                let emergence = 1.0 - 0.32 * fade * crown.root_strength(row.center, arc);
                (source.w, crown.gain(row.center, arc, luma), emergence)
            })
            .collect();
        let source_root = guide.rows[0].center;
        let anchor = roots.root(
            GuideId {
                cards: source,
                card: guide.id as u32,
            },
            source_root,
        );
        let delta = anchor - source_root;
        for row in &mut guide.rows {
            row.center += delta;
        }
        if let Some(rig) = rig {
            baked.contacts += rig.pose(&mut guide.rows, frame);
        }
        baked.bangs += usize::from(bang);
        let count = base + (extra as f32 * fringe_scale).floor() as usize;
        if bang {
            baked.fringe_followers += count;
        }
        let row_offset = packet.rows.len() as u32;
        packet.rows.extend(guide.rows.iter().zip(pigment).map(
            |(row, (coverage, gain, emergence))| GroomGuideRowGpu {
                center_coverage: row.center.extend(coverage).to_array(),
                across: row.half_width.extend(emergence).to_array(),
                normal: row.normal.extend(gain).to_array(),
            },
        ));
        for index in 0..count {
            packet.followers.push(follower(
                guide,
                index,
                count,
                [row_offset, segment_offset as u32],
                albedo,
                bang_tip,
            ));
            segment_offset += guide.rows.len() - 1;
        }
        baked.volume_guides.push(HairStrand {
            root_pos: guide.rows[0].center,
            root_normal: guide.rows[0].normal,
            control_points: guide.rows[1..].iter().map(|r| r.center).collect(),
            widths: vec![0.0018 + count as f32 * 0.00019; guide.rows.len()],
            tint: Vec3::ONE,
        });
        baked.guide_count += 1;
    }
    baked
}

/// Short underlayers fill the temple openings between source cards. They start
/// against the skull, sweep back over the sides and sit inside the longer locks.
pub(super) fn fill_temples(
    (eye_min, eye_max): (Vec3, Vec3),
    rig: Option<&TurnRig>,
    frame: Option<u16>,
    packet: &mut PersonaGroomGpu,
) -> usize {
    let eye = (eye_min + eye_max) * 0.5;
    let span = eye_max.x - eye_min.x;
    if !eye.is_finite() || !span.is_finite() || span <= 0.001 {
        return 0;
    }
    const SWEEPS: usize = 9;
    const ROWS: usize = 16;
    let crown = CrownPigment { eye, span };
    let mut segment = packet.segment_count();
    let density = ((SEGMENT_BUDGET.saturating_sub(segment)) / (2 * SWEEPS * (ROWS - 1))).min(22);
    if density == 0 {
        return 0;
    }
    for (side_index, side) in [-1.0, 1.0].into_iter().enumerate() {
        for j in 0..SWEEPS {
            let sweep = 2.0 * j as f32 / (SWEEPS - 1) as f32 - 1.0;
            let at = |x, y, z| eye + Vec3::new(side * x, y, z) * span;
            let root = at(
                0.61 + 0.11 * sweep,
                1.04 - 0.12 * sweep,
                -0.32 - 0.27 * sweep,
            );
            let lift = at(
                0.90 + 0.03 * sweep,
                0.70 + 0.08 * sweep,
                -0.28 - 0.31 * sweep,
            );
            let turn = at(0.97 + 0.05 * sweep, 0.17, -0.54 - 0.40 * sweep);
            let tail = 0.18 * ((j * 7 % 9) as f32 / 8.0 - 0.5);
            let end = at(
                1.00 + 0.06 * sweep,
                -0.39 + 0.18 * sweep + tail,
                -0.83 - 0.49 * sweep,
            );
            let rows = (0..ROWS)
                .map(|i| {
                    let u = i as f32 / (ROWS - 1) as f32;
                    let a = root.lerp(lift, u);
                    let b = lift.lerp(turn, u);
                    let c = turn.lerp(end, u);
                    let center = a.lerp(b, u).lerp(b.lerp(c, u), u);
                    let taper = 0.026 + 0.066 * (std::f32::consts::PI * u).sin();
                    let color = Vec4::new(0.36, 0.33, 0.29, 1.0);
                    GuideRow {
                        center,
                        half_width: Vec3::Z * (span * taper),
                        normal: Vec3::X * side,
                        uv: [Vec2::ZERO; 2],
                        color: [color; 2],
                    }
                })
                .collect();
            let mut guide = Guide {
                id: 50_013 + side_index * SWEEPS + j,
                rows,
                length: root.distance(end),
                follower_count: density,
            };
            let stagger = 0.17 * jitter(guide.id, 39);
            let optics: [(f32, f32); ROWS] = std::array::from_fn(|i| {
                let u = i as f32 / (ROWS - 1) as f32;
                let arc = guide.length * u;
                // Ease the interior locks in below the crown and stagger
                // their coverage along neighboring curves.
                let emergence = CrownPigment::smooth(0.09 + stagger, 0.55 + stagger, u);
                let interior = 0.55 + 0.45 * CrownPigment::smooth(0.20, 0.77, u);
                (
                    crown.gain(guide.rows[i].center, arc, 0.32) * interior,
                    emergence,
                )
            });
            if let Some(rig) = rig {
                rig.pose(&mut guide.rows, frame);
            }
            let start = packet.rows.len() as u32;
            packet.rows.extend(
                guide
                    .rows
                    .iter()
                    .zip(optics)
                    .map(|(row, (gain, emergence))| GroomGuideRowGpu {
                        center_coverage: row.center.extend(0.74).to_array(),
                        across: row.half_width.extend(emergence).to_array(),
                        normal: row.normal.extend(gain).to_array(),
                    }),
            );
            for i in 0..density {
                let mut lay = follower(&guide, i, density, [start, segment as u32], None, None);
                lay.span[3] = 0;
                let noise = jitter(guide.id, i);
                for channel in &mut lay.tint_radius[..3] {
                    *channel *= 0.73 + 0.19 * noise;
                }
                lay.tint_radius[3] = 0.00050 + 0.00010 * noise;
                packet.followers.push(lay);
                segment += ROWS - 1;
            }
        }
    }
    2 * SWEEPS * density
}

/// Tapered surface locks span the step where the outer crown meets the inner
/// side locks. Stagger the endpoints so the new layer dissolves into both.
pub(super) fn blend_crown(
    (eye_min, eye_max): (Vec3, Vec3),
    rig: Option<&TurnRig>,
    frame: Option<u16>,
    packet: &mut PersonaGroomGpu,
) -> usize {
    let eye = (eye_min + eye_max) * 0.5;
    let span = eye_max.x - eye_min.x;
    if !eye.is_finite() || !span.is_finite() || span <= 0.001 {
        return 0;
    }
    const SWEEPS: usize = 16;
    const ROWS: usize = 14;
    let mut output = packet.segment_count();
    let count = (SEGMENT_BUDGET.saturating_sub(output) / (2 * SWEEPS * (ROWS - 1))).min(21);
    if count == 0 {
        return 0;
    }
    let crown = CrownPigment { eye, span };
    let envelope = CrownEnvelope::fit(packet, eye, span);
    for (side_index, side) in [-1.0, 1.0].into_iter().enumerate() {
        for j in 0..SWEEPS {
            let id = 61_701 + side_index * SWEEPS + j;
            let q = j as f32 / (SWEEPS - 1) as f32;
            let variation = jitter(id, 13);
            let at = |x, y, z| eye + Vec3::new(side * x, y, z) * span;
            let front_to_back = -0.16 - 1.22 * q;
            let root = at(
                0.27 + 0.32 * variation,
                1.41 + 0.10 * (q * 5.0).sin(),
                front_to_back,
            );
            let lift = at(
                0.92 + 0.11 * variation,
                1.59 - 0.12 * q,
                front_to_back + 0.13,
            );
            let side_pos = at(
                1.25 - 0.17 * q,
                1.04 - 0.09 * variation,
                front_to_back - 0.11,
            );
            let tail = at(
                1.16 - 0.10 * q,
                0.49 + 0.24 * variation,
                front_to_back - 0.32,
            );
            let neutral = Vec4::new(0.52, 0.48, 0.43, 1.0);
            let rows: Vec<_> = (0..ROWS)
                .map(|i| {
                    let u = i as f32 / (ROWS - 1) as f32;
                    let a = root.lerp(lift, u);
                    let b = lift.lerp(side_pos, u);
                    let c = side_pos.lerp(tail, u);
                    GuideRow {
                        center: a.lerp(b, u).lerp(b.lerp(c, u), u),
                        half_width: Vec3::Z
                            * (span * (0.035 + 0.06 * (u * std::f32::consts::PI).sin())),
                        normal: (side * Vec3::X + Vec3::Y * (1.0 - u)).normalize(),
                        uv: [Vec2::ZERO; 2],
                        color: [neutral; 2],
                    }
                })
                .collect();
            let mut guide = Guide {
                id,
                rows,
                length: root.distance(tail),
                follower_count: count,
            };
            let gain: [f32; ROWS] = std::array::from_fn(|i| {
                crown.gain(
                    guide.rows[i].center,
                    guide.length * i as f32 / (ROWS - 1) as f32,
                    0.49,
                )
            });
            if let Some(rig) = rig {
                rig.pose(&mut guide.rows, frame);
            }
            for row in &mut guide.rows {
                row.center = envelope.recess(row.center, row.half_width);
            }
            let start = packet.rows.len() as u32;
            for (i, (&row, gain)) in guide.rows.iter().zip(gain).enumerate() {
                let u = i as f32 / (ROWS - 1) as f32;
                let taper = CrownPigment::smooth(0.04, 0.31, u)
                    * (1.0 - CrownPigment::smooth(0.60, 1.0, u));
                packet.rows.push(GroomGuideRowGpu {
                    center_coverage: row.center.extend(0.90).to_array(),
                    across: row.half_width.extend(taper).to_array(),
                    normal: row.normal.extend(gain).to_array(),
                });
            }
            for i in 0..count {
                let mut fiber = follower(&guide, i, count, [start, output as u32], None, None);
                fiber.span[3] = 0;
                fiber.tint_radius[3] = 0.00032 + 0.00019 * jitter(id, i);
                packet.followers.push(fiber);
                output += ROWS - 1;
            }
        }
    }
    2 * SWEEPS * count
}

/// The upper silhouette already authored by the groom, sampled in the posed
/// frame. The blending locks must stay within it from the front and profile.
struct CrownEnvelope {
    eye: Vec3,
    span: f32,
    sides: [[f32; 64]; 2],
    crest: [f32; 64],
}

impl CrownEnvelope {
    fn station(value: f32, offset: f32) -> f32 {
        (value * 25.0 + offset).clamp(0.0, 63.0)
    }

    fn fit(packet: &PersonaGroomGpu, eye: Vec3, span: f32) -> Self {
        let mut envelope = Self {
            eye,
            span,
            sides: [[0.0; 64]; 2],
            crest: [0.0; 64],
        };
        for row in &packet.rows {
            let p = (Vec4::from_array(row.center_coverage).truncate() - eye) / span;
            let half = Vec4::from_array(row.across).truncate().abs() / span;
            let height = Self::station(p.y, 14.0).round() as usize;
            let depth = Self::station(p.z, 48.0).round() as usize;
            for i in height.saturating_sub(1)..=(height + 1).min(63) {
                envelope.sides[0][i] = envelope.sides[0][i].max(-p.x + half.x);
                envelope.sides[1][i] = envelope.sides[1][i].max(p.x + half.x);
            }
            for i in depth.saturating_sub(1)..=(depth + 1).min(63) {
                envelope.crest[i] = envelope.crest[i].max(p.y + half.y);
            }
        }
        envelope
    }

    fn limit(values: &[f32; 64], station: f32) -> f32 {
        let lo = station.floor() as usize;
        let hi = (lo + 1).min(63);
        values[lo] + (values[hi] - values[lo]) * station.fract()
    }

    fn recess(&self, point: Vec3, width: Vec3) -> Vec3 {
        let mut p = (point - self.eye) / self.span;
        let half = width.abs() / self.span;
        let peak = Self::limit(&self.crest, Self::station(p.z, 48.0));
        if peak > 0.2 {
            p.y = p.y.min(peak - half.y - 0.032);
        }
        let side = usize::from(p.x >= 0.0);
        let edge = Self::limit(&self.sides[side], Self::station(p.y, 14.0));
        if edge > 0.2 {
            p.x = p.x.signum() * p.x.abs().min((edge - half.x - 0.055).max(0.0));
        }
        self.eye + p * self.span
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fades_backing_outside_crown_and_bangs() {
        assert!(backing_profile(0.0, 0.075, false) > 0.95);
        assert_eq!(backing_profile(0.70, 0.095, false), 0.0);
        assert_eq!(backing_profile(0.1, 0.020, false), 0.0);
        assert!(backing_profile(0.75, 0.01, true) > 0.70);
    }

    #[test]
    fn dark_roots_transition_gradually_and_share_tone_across_locks() {
        let crown = CrownPigment {
            eye: Vec3::ZERO,
            span: 0.085,
        };
        let dye = |h, arc, pigment| crown.gain(Vec3::new(0.008, h, -0.028), arc, pigment);
        assert!(dye(0.135, 0.0, 0.08) < 0.36);
        assert!(dye(0.045, 0.10, 0.30) > 0.97);
        assert!(crown.gain(Vec3::new(0.080, 0.126, -0.028), 0.0, 0.08) > 0.65);
        assert!((dye(0.09, 0.03, 0.03) - dye(0.09, 0.03, 0.62)).abs() < 0.10);
        for mm in 45..135 {
            let y = mm as f32 * 0.001;
            assert!((dye(y, 0.04, 0.35) - dye(y + 0.001, 0.04, 0.35)).abs() < 0.018);
        }
    }
}
