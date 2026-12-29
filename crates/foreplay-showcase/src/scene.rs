//! Assembles the whole island: layout + every content module + road ribbons,
//! inland water (lake, plunge pool, river) and the waterfall curtains.

mod assembly;
mod city;
pub(crate) use city::{City, read as read_district, site_key as district_key, write as write_district};

use crate::layout::{Layout, LAKE_LEVEL, POOL_LEVEL};
use crate::mesh::{Content, InstancedSet, Mesh, Vertex};
use std::borrow::Cow;
use bevy_math::{Vec2, Vec3};

/// Per-launch check shared by the district workers and their queued lots.
pub(crate) type CheckActive<'a> = dyn Fn() -> Result<(), String> + Sync + 'a;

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

pub(crate) struct IslandAssets {
    content: Content,
    roads: Mesh,
    inland_water: Mesh,
    atlas: image::RgbaImage,
}

/// Each draw source can be released after its own final upload. Callers
/// rendering another view borrow their scene, island startup moves it in.
/// Neither route needs to clone a mesh.
pub(crate) struct DrawInputs<'a> {
    pub layout: &'a Layout,
    pub opaque: Cow<'a, Mesh>,
    pub glass: Cow<'a, Mesh>,
    pub instanced: Cow<'a, [InstancedSet]>,
    pub roads: Cow<'a, Mesh>,
    pub inland_water: Cow<'a, Mesh>,
    pub atlas: Cow<'a, image::RgbaImage>,
}

impl Scene {
    pub(crate) fn draw_inputs(&self) -> DrawInputs<'_> {
        DrawInputs {
            layout: &self.layout,
            opaque: Cow::Borrowed(&self.content.opaque),
            glass: Cow::Borrowed(&self.content.glass),
            instanced: Cow::Borrowed(&self.content.instanced),
            roads: Cow::Borrowed(&self.roads),
            inland_water: Cow::Borrowed(&self.inland_water),
            atlas: Cow::Borrowed(&self.atlas),
        }
    }

    pub(crate) fn take_upload(&mut self) -> IslandAssets {
        use std::mem::take;
        IslandAssets {
            content: take(&mut self.content),
            roads: take(&mut self.roads),
            inland_water: take(&mut self.inland_water),
            atlas: take(&mut self.atlas),
        }
    }
}

impl IslandAssets {
    pub(crate) fn into_draw_inputs(self, layout: &Layout) -> DrawInputs<'_> {
        DrawInputs {
            layout,
            opaque: Cow::Owned(self.content.opaque),
            glass: Cow::Owned(self.content.glass),
            instanced: Cow::Owned(self.content.instanced),
            roads: Cow::Owned(self.roads),
            inland_water: Cow::Owned(self.inland_water),
            atlas: Cow::Owned(self.atlas),
        }
    }

    pub(crate) fn with_layout(self, layout: Layout) -> Scene {
        let Self { content, roads, inland_water, atlas } = self;
        Scene { layout, content, roads, inland_water, atlas }
    }
}

impl Scene {
    /// The same TerrainForge island as a new sandbox.
    pub fn build() -> Self {
        Self::build_level(crate::launch::DEFAULT_LEVEL)
    }

    /// One of [`crate::launch::LEVELS`].
    pub fn build_level(level: &str) -> Self {
        let layout = Self::level_layout_while(level, &|| true).expect("unconditional scene layout");
        Self::assets(level, &layout).with_layout(layout)
    }

    pub(crate) fn level_layout_while(level: &str, wanted: &(dyn Fn() -> bool + Sync)) -> Option<Layout> {
        let t = std::time::Instant::now();
        let layout = crate::launch::level_layout_while(level, wanted)?;
        crate::load_log::note(&format!("[scene] layout {:?}", t.elapsed()));
        Some(layout)
    }

    pub(crate) fn assets(level: &str, layout: &Layout) -> IslandAssets {
        Self::assets_checked(level, layout, &|| Ok(())).expect("unconditional scene build")
    }

    // Separate threads let the house batches share the bake pool while
    // independent builders wait for their own prototypes and cache reads.
    fn districts(layout: &Layout, city: Option<&City>, active: &CheckActive<'_>, t: std::time::Instant) -> Result<[Content; 4], String> {
        enum Part {
            District(fn(&Layout, &CheckActive<'_>) -> Result<Content, String>),
            Marine,
            Vegetation,
        }
        let parts = [
            ("town", Part::District(crate::town::build_checked)),
            ("harbour", Part::District(crate::harbor::build_for_scene)),
            ("marine", Part::Marine),
            ("vegetation", Part::Vegetation),
        ];
        std::thread::scope(|s| {
            let part = |name: &str| std::thread::Builder::new().name(name.into()).stack_size(8 << 20);
            let caves = part("caves").spawn_scoped(s, || {
                for &which in crate::cave::Which::all(layout) {
                    active()?;
                    crate::cave::IslandCave::get(layout, which);
                }
                Ok::<_, String>(())
            }).expect("a thread");
            let made = parts.map(|(name, job)| {
                let run = move || {
                    active()?;
                    let made = match job {
                        Part::District(build) => {
                            let make = || build(layout, active);
                            match city {
                                Some(city) => city.district_checked(name, layout, active, make)?,
                                None => make()?,
                            }
                        }
                        Part::Marine => crate::marine::build_for_scene(layout, city),
                        Part::Vegetation => {
                            let make = || crate::vegetation::build(layout);
                            match city {
                                Some(city) => city.content(name, layout, make),
                                None => make(),
                            }
                        }
                    };
                    crate::load_log::note(&format!("[scene] {name} {:?}", t.elapsed()));
                    Ok::<_, String>(made)
                };
                part(name).spawn_scoped(s, run).expect("a thread")
            });
            // Join every job before propagating any cancellation or releasing
            // shared lighting. Keep assembly order independent of finish order.
            let [town, harbour, marine, vegetation] = made.map(|m| m.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
            let caves = caves.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
            caves?;
            Ok([town?, harbour?, marine?, vegetation?])
        })
    }

    pub(crate) fn assets_checked(level: &str, layout: &Layout, active: &CheckActive<'_>) -> Result<IslandAssets, String> {
        active()?;
        let t = std::time::Instant::now();
        let city = city::City::new(level, layout);
        active()?;
        crate::light_book::open();
        let districts = Self::districts(layout, city.as_ref(), active, t);
        crate::riviera::release_unused();
        crate::load_log::note(&format!("[scene] all parts {:?}", t.elapsed()));
        // All district jobs have joined. Release their lighting pages even
        // when we skip the remaining terrain, atlas and rail work.
        let built = districts.and_then(|parts| active().map(|()| parts)).inspect_err(|_| crate::light_book::save())?;
        let mut pieces = assembly::Assembly::default();
        for content in built {
            pieces.push(content);
        }

        // Once the district builders have released their prototypes, overlap the independent
        // terrain, rail and atlas passes. Keep the same mesh order whichever finishes first.
        let (terrain, (cliff, railway)) = crate::workers::both(
            || {
                active()?;
                let atlas = crate::vegetation::foliage_atlas();
                active()?;
                let mut roads = crate::road::mesh(layout);
                active()?;
                roads.append(&crate::road::dirt_mesh(layout), bevy_math::Mat4::IDENTITY);
                active()?;
                Ok::<_, String>((atlas, roads, build_inland_water(layout)))
            },
            || crate::workers::both(
                || active().map(|()| layout.cliff.mesh(layout)),
                || {
                    let railway = || active().map(|()| crate::railway::build(layout));
                    match &city {
                        Some(city) => city.district_checked("railway", layout, active, railway),
                        None => railway(),
                    }
                },
            ),
        );
        crate::light_book::save();
        crate::riviera::release_unused();
        let (atlas, roads, inland_water) = terrain?;
        let (cliff, railway) = (cliff?, railway?);
        active()?;
        pieces.solid(cliff);
        pieces.solid(crate::ledge::mesh(&layout.shelves));
        pieces.solid(crate::skatepark::mesh(layout));
        for [opaque, glass] in layout.rinks().map(crate::rink::mesh) {
            pieces.push(Content { opaque, glass, ..Content::default() });
        }
        pieces.cascade(&layout.cascade.mesh);
        for &which in crate::cave::Which::all(layout) {
            active()?;
            let cave = crate::cave::IslandCave::get(layout, which);
            pieces.solid(cave.mesh(layout, which));
            pieces.solid(cave.lanterns());
        }
        crate::railway::clear(layout, &mut pieces.instanced);
        pieces.push(railway);
        active()?;
        let merging = std::time::Instant::now();
        let content = pieces.finish();
        active()?;
        crate::load_log::note(&format!("[scene] ordered mesh merge {:?}", merging.elapsed()));
        let inst: usize = content.instanced.iter().map(|s| s.mesh.triangle_count() * s.instances.len()).sum();
        crate::load_log::note(&format!(
            "[scene] opaque {} tris, glass {} tris, roads {} tris, {} instanced sets ({} tris)",
            content.opaque.triangle_count(),
            content.glass.triangle_count(),
            roads.triangle_count(),
            content.instanced.len(),
            inst
        ));
        Ok(IslandAssets { content, roads, inland_water, atlas })
    }

    /// Only what stands within `r` metres of `at`; the land stays, and with it its roads and the
    /// rock of its cliffs. For pictures on a machine without the memory for the whole island.
    #[must_use]
    pub fn within(mut self, at: Vec3, r: f32) -> Self {
        let near = |p: [f32; 3]| Vec2::new(p[0] - at.x, p[2] - at.z).length() < r;
        for m in [&mut self.content.opaque, &mut self.content.glass] {
            let old = std::mem::take(m);
            let mut new = vec![u32::MAX; old.vertices.len()];
            for t in old.indices.chunks_exact(3).filter(|t| { let v = &old.vertices[t[0] as usize]; v.mat == crate::mesh::mat::ROCK || near(v.pos) }) {
                for &i in t {
                    if new[i as usize] == u32::MAX {
                        new[i as usize] = m.vertices.len() as u32;
                        m.vertices.push(old.vertices[i as usize]);
                    }
                    m.indices.push(new[i as usize]);
                }
            }
        }
        for s in &mut self.content.instanced {
            if s.swim.is_empty() {
                s.instances.retain(|i| near(i.pos.to_array()));
            } else {
                (s.instances, s.swim) = std::mem::take(&mut s.instances).into_iter().zip(std::mem::take(&mut s.swim)).filter(|(i, _)| near(i.pos.to_array())).unzip();
            }
        }
        self.content.instanced.retain(|s| !s.instances.is_empty());
        self
    }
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
        let half = lay.river_width[i] * 0.5 + 6.5;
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

    #[test]
    fn stopped_scene_joins_every_district_and_cave_job() {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let layout = Layout::with_grid(16, 8, 1.0);
        let stopped = AtomicUsize::new(0);
        let active = || {
            stopped.fetch_add(1, Relaxed);
            Err("closed".to_owned())
        };
        let result = Scene::districts(&layout, None, &active, std::time::Instant::now());
        assert_eq!(result.err().as_deref(), Some("closed"));
        assert_eq!(stopped.load(Relaxed), 5);
        assert!(layout.harbor_volumes.get().is_none());
    }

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
        let layouts = [0, 1].map(|_| crate::launch::level_layout(crate::launch::DEFAULT_LEVEL));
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
