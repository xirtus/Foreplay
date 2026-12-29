//! Trail Island: Fernbank Island with its open country grown by TerrainForge
//! (`foreplay_terrain::landform::MapConfig`), the starting land of every new game.
//!
//! The town, the harbour, the paved roads, the lake, the river, the falls and the cave stay where
//! they are, so everything built for them works here too. Between them the ground gets rock layers,
//! valleys, rough dirt roads, bike trails, animal trails and ledges to climb.

use crate::cave::file;
use crate::layout::{cliff_halfwidth, cliff_z, Field, Layout, Road, RoadKind};
use crate::noise::smoothstep;
use bevy_math::{Vec2, Vec3};
use foreplay_terrain::landform::{MapConfig, MapPlace, PathKind, RouteStation};
use foreplay_terrain::HeightField;

/// Metres over which the grown land meets the land that stays.
const MEET: (f32, f32) = (2.0, 24.0);

/// What this island asks of TerrainForge.
fn config(seed: u64) -> MapConfig {
    let mut c = MapConfig { seed, size_m: 1100.0, roads: 5, ..MapConfig::new(MapPlace::Highland) };
    c.paths.sea_m = Some(0.0);
    c.paths.spacing_m = 60.0;
    c
}

/// The island's layout with the grown land in it.
pub fn layout(seed: u64) -> Layout {
    layout_while(seed, &|| true).expect("unconditional trail layout")
}

pub(crate) fn layout_while(seed: u64, wanted: &(dyn Fn() -> bool + Sync)) -> Option<Layout> {
    let (mut lay, fields) = Layout::with_earthworks(wanted, |lay, fields| {
        grow(lay, &config(seed), fields, wanted).expect("the island's land")
    })?;
    lay.open_mine(&fields);
    wanted().then_some(())?;
    // last, so the land and its ledges don't depend on them
    lay.build_skatepark(&fields);
    drop(fields);
    lay.level_greek_square();
    crate::sea_door::SeaDoor::form(&mut lay);
    wanted().then_some(())?;
    let railway = crate::railway::Railway::survey(&lay);
    railway.form(&mut lay);
    lay.railway = Some(std::sync::Arc::new(railway));
    wanted().then_some(lay)
}

/// What grows, on the grid of the layout. It goes into a file, because growing takes seconds.
struct Land {
    /// The whole ground, old and new.
    height: Vec<f32>,
    /// Bare trodden ground 0..1.
    worn: Vec<f32>,
    ecology: Vec<[u8; 4]>,
    /// Kind (`-1` for a bike trail, else the width of a dirt road) and points of every line.
    lines: Vec<(f32, Vec<Vec3>)>,
}

fn grow(
    lay: &mut Layout, config: &MapConfig, fields: &[Field], wanted: &(dyn Fn() -> bool + Sync),
) -> foreplay_terrain::Result<Option<()>> {
    let t = std::time::Instant::now();
    // tests always grow it
    let path = if cfg!(test) { None } else { file::folder().map(|d| d.join(name(lay, config))) };
    let kept = path.as_deref().and_then(file::read).and_then(|b| Land::from_bytes(&b, lay.height.data.len()));
    let read = kept.is_some();
    let land = if let Some(land) = kept {
        land
    } else {
        crate::load_log::note("[wild] growing the island's land; later starts read it from a file");
        let Some(land) = cook(lay, config, fields, wanted)? else { return Ok(None) };
        if !wanted() { return Ok(None); }
        if let Some(Err(e)) = path.map(|p| file::write(&p, NAME, &land.to_bytes())) {
            crate::load_log::note(&format!("[wild] not kept: {e}"));
        }
        land
    };
    if !wanted() { return Ok(None); }
    lay.height.data = land.height;
    lay.ecology = land.ecology;
    for (k, &worn) in land.worn.iter().enumerate() {
        let dirt = &mut lay.masks.data[k][2];
        *dirt = dirt.max(worn);
        lay.clear.data[k] = lay.clear.data[k].max(smoothstep(0.1, 0.5, worn));
    }
    for (width, pts) in land.lines {
        if width < 0.0 {
            lay.trails.push(pts);
        } else {
            lay.roads.push(Road { pts, width, kind: RoadKind::Dirt, closed: false });
        }
    }
    if !wanted() { return Ok(None); }
    lay.paint_forest(fields);
    if !wanted() { return Ok(None); }
    lay.cliff = crate::cliff::Cliff::build(lay);
    if !wanted() { return Ok(None); }
    lay.shelves = crate::ledge::grow(lay);
    crate::load_log::note(&format!("[wild] {} trails, {} roads, {} in {:?}", lay.trails.len(), lay.roads.len(), if read { "read" } else { "grown" }, t.elapsed()));
    Ok(Some(()))
}

const NAME: &str = "trail-island-";

/// The name changes with the code, the settings and the island below.
fn name(lay: &Layout, config: &MapConfig) -> String {
    let mut key = file::hash(foreplay_terrain::landform::cook_id(), include_bytes!("wild.rs"));
    key = file::hash(key, include_bytes!("layout.rs"));
    key = file::hash(key, include_bytes!("layout/fields.rs"));
    key = file::hash(key, include_bytes!("noise.rs"));
    key = file::hash(key, format!("{config:?}").as_bytes());
    // A moved place changes the paths even when its elevation is unchanged.
    let sites = [
        lay.town.plaza, lay.harbor.plaza, lay.lake_center, lay.pool_center,
        lay.bunker_door, lay.lookout, lay.spire,
    ];
    let cave = [lay.cave.at(-12.0, 0.0), lay.cave.at(24.0, 0.0)];
    key = file::hash(key, bytemuck::cast_slice(&sites.map(|p| p.to_array())));
    key = file::hash(key, bytemuck::cast_slice(&cave.map(|p| p.to_array())));
    key = file::hash(key, bytemuck::cast_slice(&[lay.town.radius, lay.pool_radius]));
    for line in [&lay.river, &lay.crawl_trail] {
        key = file::hash(key, &(line.len() as u64).to_le_bytes());
        for p in line {
            key = file::hash(key, bytemuck::cast_slice(&p.to_array()));
        }
    }
    key = file::hash(key, bytemuck::cast_slice(&lay.river_width));
    key = file::hash(key, bytemuck::cast_slice(&lay.height.data));
    key = file::hash(key, bytemuck::cast_slice(&lay.masks.data));
    key = file::hash(key, bytemuck::cast_slice(&lay.clear.data));
    format!("{NAME}{key:016x}.bin")
}

impl Land {
    fn to_bytes(&self) -> Vec<u8> {
        let mut all = self.height.clone();
        all.extend(&self.worn);
        all.extend(self.ecology.iter().copied().map(f32::from_ne_bytes));
        for (kind, pts) in &self.lines {
            all.extend([*kind, pts.len() as f32]);
            all.extend(pts.iter().flat_map(|p| p.to_array()));
        }
        bytemuck::cast_slice(&all).to_vec()
    }

    fn from_bytes(bytes: &[u8], cells: usize) -> Option<Self> {
        if bytes.len() % 4 != 0 {
            return None;
        }
        let all: Vec<f32> = bytemuck::pod_collect_to_vec(bytes);
        let (height, worn) = (all.get(..cells)?.to_vec(), all.get(cells..2 * cells)?.to_vec());
        let ecology = all.get(2 * cells..3 * cells)?.iter().copied().map(f32::to_ne_bytes).collect();
        let mut rest = &all[3 * cells..];
        let mut lines = Vec::new();
        while let [kind, len, tail @ ..] = rest {
            let (pts, after) = tail.split_at_checked(3usize.checked_mul(*len as usize)?)?;
            lines.push((*kind, pts.chunks_exact(3).map(Vec3::from_slice).collect()));
            rest = after;
        }
        rest.is_empty().then_some(Self { height, worn, ecology, lines })
    }
}

fn cook(
    lay: &Layout, config: &MapConfig, fields: &[Field], wanted: &(dyn Fn() -> bool + Sync),
) -> foreplay_terrain::Result<Option<Land>> {
    if !wanted() { return Ok(None); }
    let (nx, nz) = (lay.height.nx, lay.height.nz);
    let mut config = config.clone();
    let mut away = vec![f32::MAX; nx * nz];
    for (k, d) in away.iter_mut().enumerate() {
        let (i, j) = (k % nx, k / nx);
        let w = lay.height.world(i, j);
        let built = built(lay, k, w, fields[k].coast);
        if built || crossed(lay, k) {
            *d = 0.0;
        }
        // trails may cross the roads, and go around everything that is built
        if built && i % 8 == 0 && j % 8 == 0 && fields[k].coast > 0.0 {
            config.paths.obstacles.push([w.x, w.y, 6.0]);
        }
    }
    if !wanted() { return Ok(None); }
    distances(&mut away, nx);
    let share = |k: usize| smoothstep(MEET.0, MEET.1, away[k]);
    let mouth = lay.cave.at(-12.0, 0.0);
    for p in [Vec2::new(lay.lookout.x, lay.lookout.z + 26.0), mouth] {
        config.paths.places.push(p.to_array());
    }
    let low = lay.height.world(0, 0);
    let mut ground = HeightField::new(nx as u32, nz as u32, low, crate::layout::CELL)?;
    ground.data.copy_from_slice(&lay.height.data);
    let Some(map) = config.grow_on_while(&ground, wanted)? else { return Ok(None) };

    let mut height = lay.height.clone();
    let mut ecology = Vec::with_capacity(nx * nz);
    let mut worn = vec![0.0; nx * nz];
    for k in 0..nx * nz {
        let s = share(k);
        let old = height.data[k];
        // valleys end above the beach
        let new = map.height_field().data[k].max(old.min(2.0));
        height.data[k] = old + (new - old) * s;
        let (x, z) = ((k % nx) as u32, (k / nx) as u32);
        let road = map.land.footprint.get_f32(x, z);
        let path = smoothstep(0.08, 0.5, map.land.trodden.get_f32(x, z));
        worn[k] = road.max(path) * s;
        let g = &map.ground;
        ecology.push([g.trees.get_f32(x, z), g.grass.get_f32(x, z), g.debris.get_f32(x, z), s]
            .map(|v| (255.0 * v.clamp(0.0, 1.0)).round() as u8));
    }

    // the parts of each line that lie in the grown land
    let on = |s: &RouteStation| {
        let i = (s.center.x - low.x).round() as usize;
        let j = (s.center.z - low.y).round() as usize;
        i < nx && j < nz && share(j * nx + i) > 0.8
    };
    let mut lines = Vec::new();
    let mut open = |kind: f32, stations: &[RouteStation], least: usize, step: usize| {
        let runs = stations.chunk_by(|a, b| on(a) == on(b)).filter(|r| on(&r[0]) && r.len() >= least);
        let at = |s: &RouteStation| Vec3::new(s.center.x, height.sample(s.center.x, s.center.z), s.center.z);
        lines.extend(runs.map(|r| (kind, r.iter().step_by(step).map(at).collect())));
    };
    for r in &map.land.routes {
        open(r.spec.half_width_m * 2.0, &r.stations, 30, 3);
    }
    for p in map.land.paths.iter().filter(|p| p.kind == PathKind::Bike) {
        open(-1.0, &p.stations, 25, 1);
    }
    Ok(Some(Land { height: height.data, worn, ecology, lines }))
}

/// Ground under something that trails go around.
fn built(lay: &Layout, k: usize, w: Vec2, coast: f32) -> bool {
    let v2 = |p: Vec3| Vec2::new(p.x, p.z);
    let m = lay.masks.data[k];
    let near = |p: Vec2, r: f32| w.distance_squared(p) < r * r;
    let lake = (w - v2(lay.lake_center)) / Vec2::new(82.0, 50.0);
    coast < 0.03
        || m[1] > 0.05
        || (lay.clear.data[k] > 0.05 && m[0] <= 0.0 && m[2] <= 0.0)
        || near(v2(lay.town.plaza), lay.town.radius + 14.0)
        || near(v2(lay.harbor.plaza), 80.0)
        || lake.length() < 1.45
        || lay.river.iter().zip(&lay.river_width).any(|(p, width)| near(v2(*p), width * 0.5 + 9.0))
        || near(v2(lay.pool_center), lay.pool_radius + 14.0)
        || near(v2(lay.bunker_door), 26.0)
        || near(v2(lay.lookout), 16.0)
        || near(v2(lay.spire), 14.0)
        || near(lay.cave.at(24.0, 0.0), 40.0)
        || lay.crawl_trail.iter().any(|p| near(v2(*p), 12.0))
        || (w.y - cliff_z(w.x)).abs() < cliff_halfwidth(w.x) + 10.0
}

/// Roads and paths that were there before.
fn crossed(lay: &Layout, k: usize) -> bool {
    let m = lay.masks.data[k];
    m[0] > 0.0 || m[2] > 0.0
}

/// Metres to the nearest zero of a grid with `nx` columns, in two sweeps.
fn distances(d: &mut [f32], nx: usize) {
    let nz = d.len() / nx;
    let step = [(-1i32, 0i32, 1.0f32), (0, -1, 1.0), (-1, -1, 1.414), (1, -1, 1.414)];
    for sweep in [1i32, -1] {
        for n in 0..d.len() {
            let k = if sweep == 1 { n } else { d.len() - 1 - n };
            let (i, j) = ((k % nx) as i32, (k / nx) as i32);
            for (dx, dz, len) in step {
                let (x, z) = (i + dx * sweep, j + dz * sweep);
                if (0..nx as i32).contains(&x) && (0..nz as i32).contains(&z) {
                    d[k] = d[k].min(d[z as usize * nx + x as usize] + len * crate::layout::CELL);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_land_cook_keeps_the_authored_ground() {
        let mut lay = Layout::with_grid(5, 7, 1.0);
        lay.height.data[2] = 8.0;
        let h = lay.height.data.clone();
        assert!(grow(&mut lay, &config(1), &[], &|| false).unwrap().is_none());
        assert_eq!(lay.height.data, h);
        assert!(lay.ecology.is_empty() && lay.trails.is_empty());
    }

    #[test]
    fn moved_trail_obstacles_expire_the_land_even_on_level_ground() {
        let mut lay = Layout::with_grid(5, 7, 1.0);
        let cfg = config(1);
        let old = name(&lay, &cfg);
        lay.bunker_door.x += 8.0;
        let changed = name(&lay, &cfg);
        assert_ne!(changed, old);
        lay.crawl_trail.push(Vec3::new(-25.0, 0.0, 8.0));
        assert_ne!(changed, name(&lay, &cfg));
        assert_ne!(name(&lay, &cfg), name(&lay, &config(2)));
    }

    #[test]
    fn the_land_changes_and_what_is_built_stays() {
        let old = Layout::new();
        let new = layout(1);
        assert_eq!(old.height.data.len(), new.height.data.len());
        // The late earthworks must not affect water depth or the fitted rocks.
        let (a, b) = (&old.cascade, &new.cascade);
        assert!(!a.field.surf.is_empty() && !a.mesh.indices.is_empty());
        assert_eq!(a.field.surf, b.field.surf);
        assert_eq!(a.field.tier, b.field.tier);
        assert_eq!(a.mesh.indices, b.mesh.indices);
        assert!(bytemuck::cast_slice::<_, u8>(&a.mesh.vertices) == bytemuck::cast_slice::<_, u8>(&b.mesh.vertices));
        for p in [old.town.plaza, old.harbor.plaza, old.lake_center, old.lookout, old.bunker_door] {
            assert_eq!(old.h(p.x, p.z), new.h(p.x, p.z), "{p}");
        }
        for r in old.roads.iter().filter(|r| r.kind != RoadKind::Dirt) {
            for p in &r.pts {
                assert_eq!(old.h(p.x, p.z), new.h(p.x, p.z), "road at {p}");
            }
        }
        let moved = old.height.data.iter().zip(&new.height.data).filter(|(a, b)| (*a - *b).abs() > 0.3).count();
        assert!(moved > 100_000, "{moved} m2 of new land");
        let trails: f32 = new.trails.iter().flat_map(|t| t.windows(2)).map(|w| w[0].distance(w[1])).sum();
        assert!(trails > 8_000.0, "{trails} m of trail");
        assert!(new.roads.len() > old.roads.len() + 3);
        let wet = new.trails.iter().flatten().filter(|p| p.y < 0.3).count();
        assert_eq!(wet, 0, "trails stay ashore");
        assert!(new.ecology.iter().any(|s| s[3] == 255 && s[1] > 0));
        assert!(new.ecology.iter().any(|s| s[3] == 255 && s[2] > 0));
        let k = new.ecology.iter().position(|s| s[3] == 255 && s[0] > 0).unwrap();
        let site = new.height.world(k % new.height.nx, k / new.height.nx);
        assert_eq!(new.site_density(site, 0, 0.0), f32::from(new.ecology[k][0]) / 255.0);
        assert_eq!(old.site_density(site, 1, 0.42), 0.42);
        // the file gives back the same land
        let land = Land { ecology: new.ecology.clone(), height: new.height.data.clone(), worn: vec![0.5; new.height.data.len()], lines: vec![(3.4, new.trails[0].clone())] };
        let back = Land::from_bytes(&land.to_bytes(), land.height.len()).expect("read back");
        assert_eq!(back.ecology, land.ecology);
        assert_eq!((back.height, back.worn, back.lines), (land.height, land.worn, land.lines));
    }
}
