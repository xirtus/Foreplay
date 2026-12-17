//! Assembles the whole island: layout + every content module + road ribbons,
//! inland water (lake, plunge pool, river) and the waterfall curtains.

use crate::layout::{Layout, RoadKind, LAKE_LEVEL, POOL_LEVEL};
use crate::mesh::{mat, Content, Mesh, Paint, Vertex};
use bevy_math::{Vec2, Vec3};

/// Water surface kinds (stored in `Vertex::mat` of the water mesh).
pub mod water {
    pub const LAKE: u32 = 101;
    pub const RIVER: u32 = 102;
    pub const POOL: u32 = 103;
}

pub struct Scene {
    pub layout: Layout,
    pub content: Content,
    /// Road ribbons (asphalt), drawn as opaque.
    pub roads: Mesh,
    /// Lake / pool / river surfaces (uv = flow velocity m/s, aux = foam amount).
    pub inland_water: Mesh,
    /// Waterfall curtains (uv.x across 0..1, uv.y = metres fallen, aux = fall index).
    pub falls: Mesh,
    pub atlas: image::RgbaImage,
}

impl Scene {
    pub fn build() -> Self {
        let t = std::time::Instant::now();
        let layout = Layout::new();
        eprintln!("[scene] layout {:?}", t.elapsed());
        let mut content = Content::default();
        let t = std::time::Instant::now();
        content.merge(crate::town::build(&layout));
        eprintln!("[scene] town {:?}", t.elapsed());
        content.merge(crate::harbor::build(&layout));
        content.merge(crate::marine::build(&layout));
        eprintln!("[scene] harbour+marine {:?}", t.elapsed());
        content.merge(crate::vegetation::build(&layout));
        eprintln!("[scene] vegetation {:?}", t.elapsed());
        // high-detail escarpment rock over the stretched heightfield cliff band
        content.opaque.append(&layout.cliff.mesh(&layout), bevy_math::Mat4::IDENTITY);
        let atlas = crate::vegetation::foliage_atlas();
        let roads = build_roads(&layout);
        let inland_water = build_inland_water(&layout);
        let falls = build_falls(&layout);
        let inst: usize = content.instanced.iter().map(|s| s.mesh.triangle_count() * s.instances.len()).sum();
        eprintln!(
            "[scene] opaque {} tris, glass {} tris, roads {} tris, {} instanced sets ({} tris)",
            content.opaque.triangle_count(),
            content.glass.triangle_count(),
            roads.triangle_count(),
            content.instanced.len(),
            inst
        );
        Self { layout, content, roads, inland_water, falls, atlas }
    }
}

fn build_roads(lay: &Layout) -> Mesh {
    let mut m = Mesh::new();
    for road in &lay.roads {
        let kind_aux = match road.kind {
            RoadKind::Asphalt => 0.0,
            RoadKind::Lane => 1.0,
            _ => continue,
        };
        let p = Paint::new(mat::ASPHALT, [1.0, 1.0, 1.0]).aux(kind_aux);
        let n = road.pts.len();
        if n < 2 {
            continue;
        }
        let count = if road.closed { n + 1 } else { n };
        let half = road.width * 0.5;
        let mut arc = 0.0;
        let mut prev_row: Option<(u32, u32, u32, u32)> = None;
        for k in 0..count {
            let i = k % n;
            let c = road.pts[i];
            let prev = if road.closed || i > 0 { road.pts[(i + n - 1) % n] } else { c };
            let next = if road.closed || i + 1 < n { road.pts[(i + 1) % n] } else { c };
            let dir = Vec2::new(next.x - prev.x, next.z - prev.z).normalize_or_zero();
            let side = Vec3::new(-dir.y, 0.0, dir.x);
            if k > 0 {
                let pp = road.pts[(k - 1) % n];
                arc += Vec2::new(c.x - pp.x, c.z - pp.z).length();
            }
            let y = c.y + 0.10;
            // 4 vertices across: shoulder edge (dropped), edge, edge, shoulder edge
            let l2 = Vec3::new(c.x, 0.0, c.z) - side * (half + 0.6);
            let l1 = Vec3::new(c.x, 0.0, c.z) - side * half;
            let r1 = Vec3::new(c.x, 0.0, c.z) + side * half;
            let r2 = Vec3::new(c.x, 0.0, c.z) + side * (half + 0.6);
            let ys = |q: Vec3| lay.h(q.x, q.z).min(y) - 0.05;
            let up = Vec3::Y;
            let a = m.vertex(Vec3::new(l2.x, ys(l2), l2.z), up, Vec2::new(-half - 0.6, arc), &p);
            let b = m.vertex(Vec3::new(l1.x, y, l1.z), up, Vec2::new(-half, arc), &p);
            let cc = m.vertex(Vec3::new(r1.x, y, r1.z), up, Vec2::new(half, arc), &p);
            let d = m.vertex(Vec3::new(r2.x, ys(r2), r2.z), up, Vec2::new(half + 0.6, arc), &p);
            if let Some((pa, pb, pc, pd)) = prev_row {
                m.quad_idx(pa, a, b, pb);
                m.quad_idx(pb, b, cc, pc);
                m.quad_idx(pc, cc, d, pd);
            }
            prev_row = Some((a, b, cc, d));
        }
    }
    m.recompute_normals();
    m
}

fn water_vertex(m: &mut Mesh, pos: Vec3, kind: u32, flow: Vec2, foam: f32) -> u32 {
    let i = m.vertices.len() as u32;
    m.vertices.push(Vertex {
        pos: pos.to_array(),
        normal: [0.0, 1.0, 0.0],
        uv: flow.to_array(),
        color: [1.0; 4],
        mat: kind,
        aux: foam,
        wind: 0.0,
        ao: 1.0,
    });
    i
}

fn build_inland_water(lay: &Layout) -> Mesh {
    let mut m = Mesh::new();
    // Lake: polar fan clipped by terrain later in the shader via depth (just a disc).
    let lc = lay.lake_center;
    let ring = 96;
    let rings = 24;
    let center = water_vertex(&mut m, Vec3::new(lc.x, LAKE_LEVEL, lc.z), water::LAKE, Vec2::ZERO, 0.0);
    let mut prev: Vec<u32> = Vec::new();
    for r in 1..=rings {
        let rr = r as f32 / rings as f32;
        let mut cur = Vec::new();
        for a in 0..ring {
            let t = a as f32 / ring as f32 * std::f32::consts::TAU;
            let p = Vec3::new(lc.x + t.cos() * 150.0 * rr, LAKE_LEVEL, lc.z + t.sin() * 110.0 * rr);
            // gentle drift toward the outlet (south, +z) near the outlet
            let to_out = Vec2::new(20.0 - p.x, -40.0 - p.z);
            let flow = to_out.normalize_or_zero() * 0.25 * (1.0 - (to_out.length() / 120.0).min(1.0));
            cur.push(water_vertex(&mut m, p, water::LAKE, flow, 0.0));
        }
        for a in 0..ring {
            let b = (a + 1) % ring;
            if prev.is_empty() {
                m.tri(center, cur[b], cur[a]);
            } else {
                m.quad_idx(prev[a], prev[b], cur[b], cur[a]);
            }
        }
        prev = cur;
    }
    // Outlet channel surface: lake to the cliff lip.
    let lip_z = lay.falls.iter().map(|f| f.lip.z).fold(f32::MIN, f32::max);
    let x0 = lay.falls.first().map(|f| f.lip.x - f.width).unwrap_or(-20.0) - 6.0;
    let x1 = lay.falls.last().map(|f| f.lip.x + f.width).unwrap_or(40.0) + 6.0;
    let z0 = lc.z + 30.0;
    let steps = 30;
    let mut prev_row: Option<(u32, u32)> = None;
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let z = z0 + (lip_z - z0) * t;
        let y = LAKE_LEVEL - 0.3 * t * t;
        let speed = 0.3 + 2.2 * t * t;
        let a = water_vertex(&mut m, Vec3::new(x0, y, z), water::RIVER, Vec2::new(0.0, speed), 0.1 * t);
        let b = water_vertex(&mut m, Vec3::new(x1, y, z), water::RIVER, Vec2::new(0.0, speed), 0.1 * t);
        if let Some((pa, pb)) = prev_row {
            m.quad_idx(pa, a, b, pb);
        }
        prev_row = Some((a, b));
    }
    // Plunge pool disc.
    let pc = lay.pool_center;
    let pr = lay.pool_radius + 8.0;
    let center = water_vertex(&mut m, Vec3::new(pc.x, POOL_LEVEL, pc.z), water::POOL, Vec2::ZERO, 0.0);
    let mut prev: Vec<u32> = Vec::new();
    for r in 1..=16 {
        let rr = r as f32 / 16.0;
        let mut cur = Vec::new();
        for a in 0..64 {
            let t = a as f32 / 64.0 * std::f32::consts::TAU;
            let p = Vec3::new(pc.x + t.cos() * pr * rr, POOL_LEVEL, pc.z + t.sin() * pr * rr - 6.0 * (1.0 - rr));
            let out = Vec2::new(t.cos(), t.sin());
            let foam = pool_churn(lay, p);
            cur.push(water_vertex(&mut m, p, water::POOL, out * 0.6 * rr, foam));
        }
        for a in 0..64 {
            let b = (a + 1) % 64;
            if prev.is_empty() {
                m.tri(center, cur[b], cur[a]);
            } else {
                m.quad_idx(prev[a], prev[b], cur[b], cur[a]);
            }
        }
        prev = cur;
    }
    // River ribbon.
    let n = lay.river.len();
    let mut prev_row: Option<(u32, u32, u32)> = None;
    for i in 0..n {
        let c = lay.river[i];
        let p0 = lay.river[i.saturating_sub(1)];
        let p1 = lay.river[(i + 1).min(n - 1)];
        let dir = Vec2::new(p1.x - p0.x, p1.z - p0.z).normalize_or_zero();
        let side = Vec3::new(-dir.y, 0.0, dir.x);
        let half = lay.river_width[i] * 0.5 + 3.0;
        let speed = 0.8 + 0.6 * ((i as f32) * 0.37).sin().abs();
        let flow = dir * speed;
        let y = c.y;
        let l = water_vertex(&mut m, Vec3::new(c.x, y, c.z) - side * half, water::RIVER, flow * 0.6, 0.0);
        let mid = water_vertex(&mut m, Vec3::new(c.x, y, c.z), water::RIVER, flow, 0.0);
        let r = water_vertex(&mut m, Vec3::new(c.x, y, c.z) + side * half, water::RIVER, flow * 0.6, 0.0);
        if let Some((pl, pm, pr)) = prev_row {
            m.quad_idx(pl, l, mid, pm);
            m.quad_idx(pm, mid, r, pr);
        }
        prev_row = Some((l, mid, r));
    }
    m
}

/// Churn amount (0..1) of the plunge pool at `p`: 1 in the boil under each of
/// the three main falls (the curtains land ~7.5 m out from the lip), fading
/// over ~30 m as the aerated water spreads and the bubbles rise out.
fn pool_churn(lay: &Layout, p: Vec3) -> f32 {
    let mut m = 0.0f32;
    for f in &lay.falls {
        let c = Vec2::new(f.lip.x, f.lip.z + 7.5);
        let dx = ((p.x - c.x).abs() - f.width * 0.55).max(0.0);
        let dz = (p.z - c.y) * if p.z < c.y { 2.0 } else { 1.0 };
        let d = (dx * dx + dz * dz).sqrt();
        m = m.max((-d / 15.0).exp() * 0.75 + (-d / 5.0).exp() * 0.25);
    }
    m.min(1.0)
}

/// Side ribbons: thin falls and seeps spilling over the escarpment away from
/// the main triple fall (lip found by scanning the cliff for its sharpest drop).
pub fn side_falls(lay: &Layout) -> Vec<crate::layout::Waterfall> {
    let mut out = Vec::new();
    for (x, w) in [(-52.0f32, 2.2f32), (-34.0, 3.6), (-21.0, 1.4), (58.0, 4.2), (71.0, 1.8), (86.0, 2.8)] {
        let zc = lay.cliff_line(x);
        let mut best = (0.0f32, zc);
        let mut z = zc - 50.0;
        while z < zc + 50.0 {
            let d = lay.h(x, z) - lay.h(x, z + 3.0);
            if d > best.0 {
                best = (d, z);
            }
            z += 0.5;
        }
        if best.0 < 4.0 {
            continue;
        }
        let lip_z = best.1 - 0.5;
        let top = lay.h(x, lip_z);
        // walk down to the foot
        let mut fz = lip_z + 1.0;
        while fz < lip_z + 40.0 && lay.h(x, fz) - lay.h(x, fz + 1.0) > 0.35 {
            fz += 0.5;
        }
        let foot_y = lay.h(x, fz);
        if top - foot_y < 8.0 {
            continue;
        }
        out.push(crate::layout::Waterfall { lip: Vec3::new(x, top + 0.15, lip_z), width: w, foot: Vec3::new(x, foot_y, fz) });
    }
    out
}

fn build_falls(lay: &Layout) -> Mesh {
    let mut m = Mesh::new();
    let side = side_falls(lay);
    for (k, f) in lay.falls.iter().chain(side.iter()).enumerate() {
        let main = k < lay.falls.len();
        // Ballistic nappe: the main falls leave the lip at ~2.6 m/s; the side
        // ribbons cling to the rock face and only push out slightly.
        let v0 = if main { 2.6 } else { 0.9 };
        let drop = (f.lip.y - f.foot.y).max(1.0);
        let t_end = (2.0 * drop / 9.81).sqrt();
        let rows = 56;
        let cols = if main { 28 } else { 8 };
        // free-standing distance in front of the cliff for a side ribbon
        let run = (f.foot.z - f.lip.z).max(0.5);
        let mut grid = vec![0u32; (rows + 1) * (cols + 1)];
        for r in 0..=rows {
            let tt = r as f32 / rows as f32;
            let t = tt * t_end;
            let fall = (0.5 * 9.81 * t * t).min(drop);
            let z = if main { f.lip.z + v0 * t + 0.6 * tt } else { f.lip.z + (v0 * t).min(run * 0.6) + run * 0.45 * tt * tt };
            let y = f.lip.y - fall;
            for c in 0..=cols {
                let u = c as f32 / cols as f32;
                // the sheet fans out as it falls, edges curl back
                let spread = if main { 1.0 + 0.45 * tt } else { 1.0 + 1.4 * tt };
                let x = f.lip.x + (u - 0.5) * f.width * spread;
                let edge = ((u - 0.5).abs() * 2.0).powi(4);
                let pos = Vec3::new(x, y, z - edge * if main { 1.6 } else { 0.3 });
                let tangent = Vec3::new(0.0, -9.81 * t - 0.5, v0).normalize();
                let n = Vec3::X.cross(tangent).normalize();
                let i = m.vertices.len() as u32;
                m.vertices.push(Vertex {
                    pos: pos.to_array(),
                    normal: n.to_array(),
                    uv: [u, fall],
                    // r = sheet width in metres (streak scale), g = 1 for side ribbons
                    color: [f.width * spread, if main { 0.0 } else { 1.0 }, 1.0, 1.0],
                    mat: 0,
                    aux: k as f32,
                    wind: tt,
                    ao: 1.0,
                });
                grid[r * (cols + 1) + c] = i;
            }
        }
        for r in 0..rows {
            for c in 0..cols {
                let a = grid[r * (cols + 1) + c];
                let b = grid[r * (cols + 1) + c + 1];
                let cc = grid[(r + 1) * (cols + 1) + c + 1];
                let d = grid[(r + 1) * (cols + 1) + c];
                m.quad_idx(a, b, cc, d);
            }
        }
    }
    m
}
