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
    pub atlas: image::RgbaImage,
}

impl Scene {
    /// Fernbank Island.
    pub fn build() -> Self {
        Self::build_level(crate::launch::LEVELS[0])
    }

    /// One of [`crate::launch::LEVELS`].
    pub fn build_level(level: &str) -> Self {
        let t = std::time::Instant::now();
        let layout = crate::launch::level_layout(level);
        crate::load_log::note(&format!("[scene] layout {:?}", t.elapsed()));
        let t = std::time::Instant::now();
        let mut content = Content::default();
        crate::light_book::open();
        // the parts know nothing of each other; plain threads, as some wait for a lock while others
        // share their work out
        type Part = fn(&Layout) -> Content;
        let parts: [(&str, Part); 4] = [("town", crate::town::build), ("harbour", crate::harbor::build), ("marine", crate::marine::build), ("vegetation", crate::vegetation::build)];
        std::thread::scope(|s| {
            let part = |name: &str| std::thread::Builder::new().name(name.into()).stack_size(8 << 20);
            let caves = part("caves").spawn_scoped(s, || crate::cave::IslandCave::all(&layout)).expect("a thread");
            let made = parts.map(|(name, make)| {
                let layout = &layout;
                let run = move || {
                    let made = make(layout);
                    crate::load_log::note(&format!("[scene] {name} {:?}", t.elapsed()));
                    made
                };
                part(name).spawn_scoped(s, run).expect("a thread")
            });
            for m in made {
                content.merge(m.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
            }
            caves.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
        });
        crate::light_book::save();
        crate::load_log::note(&format!("[scene] all parts {:?}", t.elapsed()));
        // high-detail escarpment rock over the stretched heightfield cliff band
        content.opaque.append(&layout.cliff.mesh(&layout), bevy_math::Mat4::IDENTITY);
        content.opaque.append(&crate::ledge::mesh(&layout.shelves), bevy_math::Mat4::IDENTITY);
        // tiered boulder cascade under the falls
        content.opaque.append(&crate::skatepark::mesh(&layout), bevy_math::Mat4::IDENTITY);
        content.opaque.append(&layout.cascade.mesh, bevy_math::Mat4::IDENTITY);
        // the limestone cave in the hillside, and the mine
        for &which in crate::cave::Which::all(&layout) {
            let cave = crate::cave::IslandCave::get(&layout, which);
            content.opaque.append(&cave.mesh(&layout, which), bevy_math::Mat4::IDENTITY);
            content.opaque.append(&cave.lanterns(), bevy_math::Mat4::IDENTITY);
        }
        crate::railway::clear(&layout, &mut content.instanced);
        content.merge(crate::railway::build(&layout));
        let atlas = crate::vegetation::foliage_atlas();
        let roads = build_roads(&layout);
        let inland_water = build_inland_water(&layout);
        let inst: usize = content.instanced.iter().map(|s| s.mesh.triangle_count() * s.instances.len()).sum();
        crate::load_log::note(&format!(
            "[scene] opaque {} tris, glass {} tris, roads {} tris, {} instanced sets ({} tris)",
            content.opaque.triangle_count(),
            content.glass.triangle_count(),
            roads.triangle_count(),
            content.instanced.len(),
            inst
        ));
        Self { layout, content, roads, inland_water, atlas }
    }
}

/// The road without what lies on bridges, which bring their own. Each part, and whether it is a ring.
fn off_bridges(lay: &Layout, road: &crate::layout::Road) -> Vec<(Vec<Vec3>, bool)> {
    // where the walls of a bridge end, if the point lies between them
    let on = |p: Vec3| {
        lay.bridges.iter().find_map(|&(c, yaw, span)| {
            let along = Vec3::new(yaw.sin(), 0.0, yaw.cos());
            let d = (p - c).with_y(0.0);
            let (t, half) = (d.dot(along), span * 0.5 + 5.9);
            (t.abs() < half && (d - along * t).length() < 5.0).then_some((c, along * half))
        })
    };
    let mut line = road.pts.clone();
    if !line.iter().any(|p| on(*p).is_some()) {
        return vec![(line, road.closed)];
    }
    if road.closed {
        // a ring starts on a bridge, so that no part goes over its end
        let k = line.iter().position(|p| on(*p).is_some()).unwrap_or(0);
        line.rotate_left(k);
        line.push(line[0]);
    }
    let mut out: Vec<Vec<Vec3>> = vec![Vec::new()];
    let end = |(c, half): (Vec3, Vec3), p: Vec3| {
        let q = if (p - c).dot(half) > 0.0 { c + half } else { c - half };
        q - Vec3::Y * 0.10
    };
    let mut before: Option<(Vec3, Vec3)> = None;
    for p in line {
        let now = on(p);
        let part = out.len() - 1;
        match (before, now) {
            (Some(b), None) => out.push(vec![end(b, p), p]),
            (None, Some(b)) => {
                if let Some(last) = out[part].last().copied() {
                    out[part].push(end(b, last));
                }
            }
            (None, None) => out[part].push(p),
            (Some(_), Some(_)) => {}
        }
        before = now;
    }
    out.into_iter().filter(|p| p.len() > 1).map(|p| (p, false)).collect()
}

fn build_roads(lay: &Layout) -> Mesh {
    let mut m = Mesh::new();
    for (road, pts, closed) in lay.roads.iter().filter(|r| matches!(r.kind, RoadKind::Asphalt | RoadKind::Lane)).flat_map(|r| off_bridges(lay, r).into_iter().map(move |(p, c)| (r, p, c))) {
        let kind_aux = match road.kind {
            RoadKind::Asphalt => 0.0,
            RoadKind::Lane => 1.0,
            _ => continue,
        };
        let p = Paint::new(mat::ASPHALT, [1.0, 1.0, 1.0]).aux(kind_aux);
        let n = pts.len();
        if n < 2 {
            continue;
        }
        let count = if closed { n + 1 } else { n };
        let half = road.width * 0.5;
        let mut arc = 0.0;
        let mut prev_row: Option<(u32, u32, u32, u32)> = None;
        for k in 0..count {
            let i = k % n;
            let c = pts[i];
            let prev = if closed || i > 0 { pts[(i + n - 1) % n] } else { c };
            let next = if closed || i + 1 < n { pts[(i + 1) % n] } else { c };
            let dir = Vec2::new(next.x - prev.x, next.z - prev.z).normalize_or_zero();
            let side = Vec3::new(-dir.y, 0.0, dir.x);
            if k > 0 {
                let pp = pts[(k - 1) % n];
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
    for r in 1..=40 {
        let rr = r as f32 / 40.0;
        let mut cur = Vec::new();
        for a in 0..160 {
            let t = a as f32 / 160.0 * std::f32::consts::TAU;
            let p = Vec3::new(pc.x + t.cos() * pr * rr, POOL_LEVEL, pc.z + t.sin() * pr * rr - 6.0 * (1.0 - rr));
            let out = Vec2::new(t.cos(), t.sin());
            let foam = pool_impact_dist(lay, p);
            cur.push(water_vertex(&mut m, p, water::POOL, out * 0.6 * rr, foam));
        }
        for a in 0..160 {
            let b = (a + 1) % 160;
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

/// Distance (m) from `p` to the plunge-pool impact line: every cascade chute
/// that lands in the pool (Gemini measures `wf_impact_zone` / `wf_boil_core`
/// along the whole 26 m foot line rather than a single plunge point). Stored in
/// the pool vertices' foam slot; the water shader turns it into the impact
/// zone and boil core.
fn pool_impact_dist(lay: &Layout, p: Vec3) -> f32 {
    let mut d = 60.0f32;
    for s in &lay.cascade.lips {
        let t = s.vel_tau[3];
        let ix = s.pos_q[0] + s.vel_tau[0] * t;
        let iz = s.pos_q[2] + s.vel_tau[2] * t;
        let iy = s.pos_q[1] + s.vel_tau[1] * t - 4.905 * t * t;
        if iy > POOL_LEVEL + 1.5 {
            continue;
        }
        let dx = ((p.x - ix).abs() - s.outward_meta[2] * 0.5).max(0.0);
        d = d.min(Vec2::new(dx, p.z - iz).length());
    }
    d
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Vertex;

    /// Built twice, everything is the same to the last bit; else the files that keep what took
    /// long to build are never found again.
    #[test]
    #[ignore = "builds the island's parts twice, takes minutes"]
    fn the_island_comes_out_the_same_twice() {
        let mut all_same = true;
        let mut same = |name: &str, a: &Mesh, b: &Mesh| {
            let bits = |v: &Vertex| bytemuck::cast::<Vertex, [u32; 16]>(*v);
            let other: Vec<usize> = (0..a.vertices.len().min(b.vertices.len())).filter(|&i| bits(&a.vertices[i]) != bits(&b.vertices[i])).collect();
            if a.vertices.len() != b.vertices.len() || a.indices != b.indices || !other.is_empty() {
                all_same = false;
                eprintln!("{name}: {} and {} vertices, {} of them differ, indices alike: {}", a.vertices.len(), b.vertices.len(), other.len(), a.indices == b.indices);
                for &i in other.iter().step_by(other.len() / 4 + 1) {
                    eprintln!("  {i}: {:?}\n  {i}: {:?}", a.vertices[i], b.vertices[i]);
                }
            }
        };
        for role in ["town.fountain", "harbour.fountain"] {
            same(role, &crate::riviera::fresh(role, &[]).solid, &crate::riviera::fresh(role, &[]).solid);
        }
        let layouts = [0, 1].map(|_| crate::launch::level_layout(crate::launch::LEVELS[0]));
        let [a, b] = &layouts;
        same("cascade", &a.cascade.mesh, &b.cascade.mesh);
        same("cliff", &a.cliff.mesh(a), &b.cliff.mesh(b));
        same("ledges", &crate::ledge::mesh(&a.shelves), &crate::ledge::mesh(&b.shelves));
        same("skatepark", &crate::skatepark::mesh(a), &crate::skatepark::mesh(b));
        type Part = fn(&Layout) -> Content;
        let parts: [(&str, Part); 5] = [("town", crate::town::build), ("harbour", crate::harbor::build), ("marine", crate::marine::build), ("vegetation", crate::vegetation::build), ("railway", crate::railway::build)];
        for (name, part) in parts {
            same(name, &part(a).opaque, &part(b).opaque);
        }
        assert!(all_same);
    }
}
