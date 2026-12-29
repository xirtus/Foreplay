// SPDX-License-Identifier: GPL-3.0-only
//! The island's static districts are expensive even when their corner lighting
//! is known. Keep the complete draw input, including every prototype and LOD.
//! Neither simulation state nor objects from the renderer enter these files.

use crate::cave::file;
use crate::cooked;
use crate::harbor::Volumes;
use crate::layout::Layout;
use crate::mesh::{Content, Instance, InstancedSet, Mesh, Vertex};
use bevy_math::{Vec2, Vec3};
use std::path::Path;

/// Per district. The big opaque buffers stream straight into their final
/// allocations, separate from the smaller glass, tiles and instance sets.
const MAX_VERTICES: usize = 1024 << 20;
const MAX_INDICES: usize = 256 << 20;
const MAX_DETAIL: usize = 256 << 20;
const MAX_HULLS: usize = 4 << 20;

pub(crate) struct City {
    dir: std::path::PathBuf,
    key: u64,
    trail: bool,
}

impl City {
    pub(super) fn new(level: &str, layout: &Layout) -> Option<Self> {
        // Tests normally exercise the actual builders, not previous installs.
        if cfg!(test) && std::env::var_os("FP_CACHE_DIR").is_none() {
            return None;
        }
        let dir = file::folder()?;
        let trail = match level {
            "trail-island" => true,
            "fernbank-island" => false,
            _ => return None,
        };
        Some(Self {
            dir,
            key: site_key(layout),
            trail,
        })
    }

    pub(crate) fn content(
        &self,
        part: &str,
        layout: &Layout,
        make: impl FnOnce() -> Content,
    ) -> Content {
        if part == "vegetation" {
            return crate::vegetation::cached(&self.dir, self.trail, self.key, layout, make);
        }
        self.district_checked(part, layout, &|| Ok(()), || Ok(make()))
            .expect("unconditional district build")
    }

    pub(super) fn district_checked(
        &self,
        part: &str,
        layout: &Layout,
        active: &super::CheckActive<'_>,
        make: impl FnOnce() -> Result<Content, String>,
    ) -> Result<Content, String> {
        active()?;
        let district = match (self.trail, part) {
            (true, "town") => "trail-town",
            (true, "harbour") => "trail-harbour",
            (false, "town") => "fernbank-town",
            (false, "harbour") => "fernbank-harbour",
            (true, "tunnel") => "trail-tunnel",
            (false, "tunnel") => "fernbank-tunnel",
            (true, "boats") => "trail-boats",
            (false, "boats") => "fernbank-boats",
            (true, "railway") if layout.railway.is_some() => "trail-railway",
            (false, "railway") if layout.railway.is_some() => "fernbank-railway",
            _ => return make(),
        };
        let recipe = self.recipe(part, layout);
        let hulls = format!("{district}-hulls-");
        let restore = || {
            // A harbour hit includes both the visual buffers and their matching collision
            // readback. A damaged or missing member rebuilds them together.
            let volumes = if part == "harbour" {
                Some(decode_volumes(&cooked::load(
                    &self.dir, &hulls, recipe, MAX_HULLS,
                )?)?)
            } else {
                None
            };
            Some((read(&self.dir, district, recipe)?, volumes))
        };
        if let Some((found, volumes)) = restore() {
            active()?;
            if volumes.is_none_or(|v| layout.harbor_volumes.set((recipe, v)).is_ok()) {
                crate::load_log::note(&format!(
                    "[city] {district} restored ({} opaque triangles)",
                    found.opaque.triangle_count()
                ));
                return Ok(found);
            }
        }
        active()?;
        let made = make()?;
        // Once we begin to publish, finish the complete set of buffers.
        // A stopped builder never supplies an empty replacement district.
        active()?;
        let keep = || {
            let mut bytes = 0;
            if part == "harbour" {
                let Some((key, volumes)) = layout.harbor_volumes.get() else {
                    return Err(std::io::Error::other("missing harbour measurements"));
                };
                let data = encode_volumes(volumes);
                if *key != recipe || data.len() > MAX_HULLS {
                    return Err(std::io::Error::other("unmatched harbour measurements"));
                }
                cooked::store(&self.dir, &hulls, recipe, &data)?;
                bytes += data.len();
            }
            write(&self.dir, district, recipe, &made).map(|n| bytes + n)
        };
        match keep() {
            Ok(n) => crate::load_log::note(&format!("[city] {district} cooked ({n} bytes)")),
            Err(e) => crate::load_log::note(&format!("[city] {district} not kept: {e}")),
        }
        Ok(made)
    }

    fn recipe(&self, part: &str, layout: &Layout) -> u64 {
        match part {
            "tunnel" | "boats" => {
                let key = file::hash(self.key, include_bytes!("../marine.rs"));
                let key = file::hash(key, include_bytes!("../sea_door.rs"));
                let key = file::hash(key, include_bytes!("../sea_life.rs"));
                file::hash(
                    key,
                    format!("{:?} {:?}", layout.tunnel, layout.sea_stacks).as_bytes(),
                )
            }
            "railway" => {
                let route = layout
                    .railway
                    .as_ref()
                    .map(|r| (&r.track, &r.stations, &r.arches));
                let key = file::hash(
                    self.key,
                    include_bytes!("../../../foreplay-crumple/src/shape.rs"),
                );
                file::hash(key, format!("{route:?}").as_bytes())
            }
            _ => self.key,
        }
    }
}

/// The builders see the final ground, including roads, clinic and railway
/// cuts. Key that exact revision in addition to the generators themselves.
pub(crate) fn site_key(lay: &Layout) -> u64 {
    let mut key = file::hash(0, env!("FP_CITY_COOK_ID").as_bytes());
    key = file::hash(key, include_bytes!("city.rs"));
    key = file::hash(key, bytemuck::cast_slice(&lay.height.data));
    key = file::hash(key, bytemuck::cast_slice(&lay.masks.data));
    key = file::hash(key, bytemuck::cast_slice(&lay.clear.data));
    let terrain = (
        lay.height.nx,
        lay.height.nz,
        lay.height.geometry(),
        &lay.roads,
        &lay.river,
        &lay.river_width,
        &lay.bridges,
    );
    let lots = (
        &lay.town,
        &lay.harbor,
        lay.bunker_door,
        lay.bunker_yaw,
        lay.lookout,
        lay.spire,
        lay.surf_beach,
        lay.surf_dir,
        lay.clinic,
        lay.railway.as_ref().map(|r| &r.line),
    );
    file::hash(key, format!("{terrain:?} {lots:?}").as_bytes())
}

pub(crate) fn write(dir: &Path, district: &str, key: u64, c: &Content) -> std::io::Result<usize> {
    let vertices: &[u8] = bytemuck::cast_slice(&c.opaque.vertices);
    let indices: &[u8] = bytemuck::cast_slice(&c.opaque.indices);
    if vertices.len() > MAX_VERTICES
        || indices.len() > MAX_INDICES
        || c.instanced.iter().any(|s| !s.swim.is_empty())
    {
        return Err(std::io::Error::other("not a cacheable static district"));
    }
    let detail = encode_detail(c);
    if detail.len() > MAX_DETAIL {
        return Err(std::io::Error::other("district details over budget"));
    }
    // Publish the description last. A failed or interrupted write just
    // sends the next game through the usual procedural builders.
    if !vertices.is_empty() || !indices.is_empty() {
        cooked::store(dir, &format!("{district}-vertices-"), key, vertices)?;
        cooked::store(dir, &format!("{district}-indices-"), key, indices)?;
    }
    cooked::store(dir, &format!("{district}-detail-"), key, &detail)?;
    Ok(vertices.len() + indices.len() + detail.len())
}

pub(crate) fn read(dir: &Path, district: &str, key: u64) -> Option<Content> {
    let detail = cooked::load(dir, &format!("{district}-detail-"), key, MAX_DETAIL)?;
    // Instance-only shards have no opaque buffers. Their first two counts are both zero.
    if detail.starts_with(&[0; 16]) {
        return decode_detail(&detail, Mesh::new());
    }
    let vertices =
        cooked::load_pod::<Vertex>(dir, &format!("{district}-vertices-"), key, MAX_VERTICES)?;
    let indices = cooked::load_pod::<u32>(dir, &format!("{district}-indices-"), key, MAX_INDICES)?;
    decode_detail(&detail, Mesh { vertices, indices })
}

fn encode_volumes(volumes: &Volumes) -> Vec<u8> {
    let mut data = Vec::new();
    data.extend_from_slice(&(volumes.len() as u64).to_le_bytes());
    for (points, bottom, top) in volumes {
        data.extend_from_slice(&(points.len() as u64).to_le_bytes());
        data.extend_from_slice(&bottom.to_le_bytes());
        data.extend_from_slice(&top.to_le_bytes());
        for p in points {
            data.extend_from_slice(&p.x.to_le_bytes());
            data.extend_from_slice(&p.y.to_le_bytes());
        }
    }
    data
}

fn decode_volumes(data: &[u8]) -> Option<Volumes> {
    let mut r = Reader(data);
    let mut volumes = Vec::new();
    for _ in 0..r.count()? {
        let count = r.count()?;
        let bottom = f32::from_le_bytes(r.take(4)?.try_into().ok()?);
        let top = f32::from_le_bytes(r.take(4)?.try_into().ok()?);
        if !bottom.is_finite() || !top.is_finite() || top < bottom || count < 3 {
            return None;
        }
        let bytes = r.take(count.checked_mul(8)?)?;
        let mut points = Vec::with_capacity(count);
        for b in bytes.chunks_exact(8) {
            let x = f32::from_le_bytes(b[..4].try_into().ok()?);
            let y = f32::from_le_bytes(b[4..].try_into().ok()?);
            if !x.is_finite() || !y.is_finite() {
                return None;
            }
            points.push(Vec2::new(x, y));
        }
        volumes.push((points, bottom, top));
    }
    r.0.is_empty().then_some(volumes)
}

fn encode_detail(c: &Content) -> Vec<u8> {
    fn count(buf: &mut Vec<u8>, n: usize) {
        buf.extend_from_slice(&(n as u64).to_le_bytes());
    }
    fn mesh(buf: &mut Vec<u8>, mesh: &Mesh) {
        count(buf, mesh.vertices.len());
        count(buf, mesh.indices.len());
        buf.extend_from_slice(bytemuck::cast_slice(&mesh.vertices));
        buf.extend_from_slice(bytemuck::cast_slice(&mesh.indices));
    }
    let mut out = Vec::new();
    count(&mut out, c.opaque.vertices.len());
    count(&mut out, c.opaque.indices.len());
    mesh(&mut out, &c.glass);
    count(&mut out, c.instanced.len());
    for set in &c.instanced {
        count(&mut out, set.name.len());
        out.extend_from_slice(set.name.as_bytes());
        out.push(u8::from(set.casts_shadow));
        mesh(&mut out, &set.mesh);
        count(&mut out, set.far.len());
        for (at, m) in &set.far {
            out.extend_from_slice(&at.to_le_bytes());
            mesh(&mut out, m);
        }
        count(&mut out, set.instances.len());
        for inst in &set.instances {
            let data = [
                inst.pos.x,
                inst.pos.y,
                inst.pos.z,
                inst.yaw,
                inst.scale.x,
                inst.scale.y,
                inst.scale.z,
                inst.tilt.x,
                inst.tilt.y,
                inst.tint[0],
                inst.tint[1],
                inst.tint[2],
                inst.phase,
            ];
            out.extend_from_slice(bytemuck::bytes_of(&data));
        }
    }
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (data, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(data)
    }

    fn count(&mut self) -> Option<usize> {
        u64::from_le_bytes(self.take(8)?.try_into().ok()?)
            .try_into()
            .ok()
    }

    fn mesh(&mut self) -> Option<Mesh> {
        let nv = self.count()?;
        let ni = self.count()?;
        let vertices =
            bytemuck::pod_collect_to_vec(self.take(nv.checked_mul(size_of::<Vertex>())?)?);
        let indices = bytemuck::pod_collect_to_vec(self.take(ni.checked_mul(size_of::<u32>())?)?);
        checked(Mesh { vertices, indices })
    }

    fn set(&mut self) -> Option<InstancedSet> {
        let n = self.count()?;
        let name = std::str::from_utf8(self.take(n)?).ok()?.to_owned();
        let casts_shadow = match self.take(1)?[0] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let mesh = self.mesh()?;
        let mut far = Vec::new();
        for _ in 0..self.count()? {
            let at = f32::from_le_bytes(self.take(4)?.try_into().ok()?);
            if !at.is_finite() || at < 0.0 {
                return None;
            }
            far.push((at, self.mesh()?));
        }
        let n = self.count()?;
        let instances = self
            .take(n.checked_mul(52)?)?
            .chunks_exact(52)
            .map(|bytes| {
                let f = bytemuck::pod_read_unaligned::<[f32; 13]>(bytes);
                if !f.iter().all(|v| v.is_finite()) {
                    return None;
                }
                Some(Instance {
                    pos: Vec3::from_slice(&f[0..3]),
                    yaw: f[3],
                    scale: Vec3::from_slice(&f[4..7]),
                    tilt: Vec2::from_slice(&f[7..9]),
                    tint: [f[9], f[10], f[11]],
                    phase: f[12],
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(InstancedSet {
            name,
            mesh,
            casts_shadow,
            far,
            instances,
            swim: Vec::new(),
        })
    }
}

fn checked(mesh: Mesh) -> Option<Mesh> {
    if mesh.indices.len() % 3 != 0
        || mesh
            .indices
            .iter()
            .any(|&i| i as usize >= mesh.vertices.len())
    {
        return None;
    }
    Some(mesh)
}

fn decode_detail(bytes: &[u8], opaque: Mesh) -> Option<Content> {
    let mut r = Reader(bytes);
    if r.count()? != opaque.vertices.len() || r.count()? != opaque.indices.len() {
        return None;
    }
    let opaque = checked(opaque)?;
    let glass = r.mesh()?;
    let mut instanced = Vec::new();
    for _ in 0..r.count()? {
        instanced.push(r.set()?);
    }
    r.0.is_empty().then_some(Content {
        opaque,
        glass,
        instanced,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Content {
        let mut m = Mesh::new();
        m.vertices = vec![
            Vertex {
                pos: [0.0, -0.0, 3.75],
                normal: [0.0, 1.0, 0.0],
                uv: [0.6, -1.0],
                color: [1.0, 0.25, 0.95, 0.4],
                ao: 0.8125,
                wind: 0.025,
                mat: 7,
                aux: -0.05,
            };
            3
        ];
        m.indices = vec![0, 2, 1];
        let inst = Instance {
            pos: Vec3::X,
            yaw: -2.0,
            scale: Vec3::new(1.2, 3.5, 0.2),
            tilt: Vec2::new(0.45, -0.85),
            tint: [0.1, 0.2, 0.3],
            phase: 6.1,
        };
        Content {
            opaque: m.clone(),
            glass: m.clone(),
            instanced: vec![InstancedSet {
                name: "tile".into(),
                mesh: m.clone(),
                casts_shadow: true,
                far: vec![(45.0, m)],
                instances: vec![inst],
                swim: Vec::new(),
            }],
        }
    }

    #[test]
    fn cancelled_district_keeps_the_previous_complete_cache_entry() {
        use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

        let tmp = std::env::temp_dir().join(format!(
            "island-city-stop-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&tmp).unwrap();
        let lay = Layout::with_grid(16, 8, 1.0);
        let city = City {
            dir: tmp.clone(),
            key: 18,
            trail: true,
        };
        write(&tmp, "trail-town", 17, &fixture()).unwrap();
        let stopped = AtomicBool::new(false);
        let active = || {
            if stopped.load(Relaxed) {
                Err("closed".to_owned())
            } else {
                Ok(())
            }
        };
        // An unfinished batch and a finished mesh just before publication
        // must both leave the old, still usable recipe alone.
        for finished in [false, true] {
            let result = city.district_checked("town", &lay, &active, || {
                if !finished {
                    return Err("closed".to_owned());
                }
                stopped.store(true, Relaxed);
                Ok(fixture())
            });
            assert_eq!(result.err().as_deref(), Some("closed"));
            assert!(read(&tmp, "trail-town", 18).is_none());
            assert!(read(&tmp, "trail-town", 17).is_some());
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn district_round_trip_keeps_all_draw_inputs_and_rejects_stale_buffers() {
        let tmp = std::env::temp_dir().join(format!(
            "island-city-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir(&tmp).unwrap();
        let built = fixture();
        write(&tmp, "trail-town", 17, &built).unwrap();
        let loaded = read(&tmp, "trail-town", 17).unwrap();
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&built.opaque.vertices),
            bytemuck::cast_slice::<_, u8>(&loaded.opaque.vertices)
        );
        assert_eq!(built.opaque.indices, loaded.opaque.indices);
        assert_eq!(encode_detail(&built), encode_detail(&loaded));
        assert!(read(&tmp, "trail-harbour", 17).is_none());
        assert!(read(&tmp, "trail-town", 18).is_none());
        // This buffer has a valid checksum, but its indices are invalid.
        cooked::store(
            &tmp,
            "trail-town-indices-",
            17,
            bytemuck::cast_slice(&[3u32, 0, 1]),
        )
        .unwrap();
        assert!(read(&tmp, "trail-town", 17).is_none());
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn restored_harbour_collisions_match_direct_mesh_readback_on_both_maps() {
        let tmp = std::env::temp_dir().join(format!("fp-harbour-hulls-{}", std::process::id()));
        let mut built = fixture();
        built.opaque.vertices[0].pos = [21.0, 13.5, 23.0];
        built.opaque.vertices[1].pos = [22.0, 12.0, 23.0];
        built.opaque.vertices[2].pos = [11.0, 31.0, 22.0];
        let corners = vec![
            Vec2::new(20.0, 21.0),
            Vec2::new(22.0, 21.0),
            Vec2::new(22.0, 23.0),
        ];
        let foundations = vec![(corners.clone(), -0.75), (vec![Vec2::ZERO; 3], -1.0)];
        for trail in [false, true] {
            let lay = Layout::with_grid(16, 8, 1.0);
            let city = City {
                dir: tmp.clone(),
                key: site_key(&lay),
                trail,
            };
            let measured = crate::harbor::mesh_volumes(&lay, &built.opaque, foundations.clone());
            assert_eq!(measured, vec![(corners.clone(), -0.75, 13.5)]);
            let data = encode_volumes(&measured);
            for end in 0..data.len() {
                assert!(decode_volumes(&data[..end]).is_none());
            }
            city.content("harbour", &lay, || {
                lay.harbor_volumes
                    .set((city.key, measured.clone()))
                    .unwrap();
                Content {
                    opaque: built.opaque.clone(),
                    ..fixture()
                }
            });
            let back = Layout::with_grid(16, 8, 1.0);
            let cached = city.content("harbour", &back, || panic!("unexpected recook"));
            let direct = crate::harbor::mesh_volumes(&back, &cached.opaque, foundations.clone());
            assert_eq!(crate::harbor::building_volumes(&back), direct);
            assert_eq!(encode_volumes(&direct), data);
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn instanced_only_shards_need_just_one_file() {
        let tmp = std::env::temp_dir().join(format!("fp-instance-shard-{}", std::process::id()));
        let built = Content {
            opaque: Mesh::new(),
            glass: Mesh::new(),
            ..fixture()
        };
        write(&tmp, "bays", 12, &built).unwrap();
        assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 1);
        let back = read(&tmp, "bays", 12).unwrap();
        assert_eq!(encode_detail(&back), encode_detail(&built));
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn no_partial_district_can_be_restored() {
        let built = fixture();
        let mut buf = encode_detail(&built);
        for end in 0..buf.len() {
            assert!(decode_detail(&buf[..end], built.opaque.clone()).is_none());
        }
        buf.push(0);
        assert!(decode_detail(&buf, built.opaque.clone()).is_none());
        buf[16..24].fill(255);
        assert!(decode_detail(&buf, built.opaque).is_none());
    }

    #[test]
    fn changing_tunnel_geometry_expires_the_marine_district_only() {
        let mut lay = Layout::with_grid(16, 8, 1.0);
        let city = City {
            dir: Default::default(),
            key: site_key(&lay),
            trail: true,
        };
        let tunnel = city.recipe("tunnel", &lay);
        let town = city.recipe("town", &lay);
        lay.tunnel.radius += 0.01;
        assert_ne!(tunnel, city.recipe("tunnel", &lay));
        assert_eq!(town, city.recipe("town", &lay));
    }

    #[test]
    fn changing_terrain_or_a_lot_expires_the_city() {
        let mut lay = Layout::with_grid(16, 8, 1.0);
        let first = site_key(&lay);
        lay.height.data[7] += 0.001;
        let hill = site_key(&lay);
        assert_ne!(first, hill);
        lay.town.plaza.x += 2.0;
        assert_ne!(hill, site_key(&lay));
    }
}
