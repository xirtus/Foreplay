// SPDX-License-Identifier: GPL-3.0-only
//! The two settlements are expensive even when their corner lighting is
//! known. Keep the complete draw input, including every prototype and LOD.
//! Neither simulation state nor objects from the renderer enter these files.

use crate::cave::file;
use crate::cooked;
use crate::layout::Layout;
use crate::mesh::{Content, Instance, InstancedSet, Mesh, Vertex};
use bevy_math::{Vec2, Vec3};
use std::path::Path;

/// Per district. The big opaque buffers stream straight into their final
/// allocations, separate from the smaller glass, tiles and instance sets.
const MAX_VERTICES: usize = 1024 << 20;
const MAX_INDICES: usize = 256 << 20;
const MAX_DETAIL: usize = 256 << 20;

pub(super) struct City {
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

    pub(super) fn content(&self, part: &str, make: impl FnOnce() -> Content) -> Content {
        let district = match (self.trail, part) {
            (true, "town") => "trail-town",
            (true, "harbour") => "trail-harbour",
            (false, "town") => "fernbank-town",
            (false, "harbour") => "fernbank-harbour",
            _ => return make(),
        };
        if let Some(found) = read(&self.dir, district, self.key) {
            crate::load_log::note(&format!(
                "[city] {district} restored ({} opaque triangles)",
                found.opaque.triangle_count()
            ));
            return found;
        }
        let made = make();
        match write(&self.dir, district, self.key, &made) {
            Ok(n) => crate::load_log::note(&format!("[city] {district} cooked ({n} bytes)")),
            Err(e) => crate::load_log::note(&format!("[city] {district} not kept: {e}")),
        }
        made
    }
}

/// The builders see the final ground, including roads, clinic and railway
/// cuts. Key that exact revision in addition to the generators themselves.
fn site_key(lay: &Layout) -> u64 {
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

fn write(dir: &Path, district: &str, key: u64, c: &Content) -> std::io::Result<usize> {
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
    cooked::store(dir, &format!("{district}-vertices-"), key, vertices)?;
    cooked::store(dir, &format!("{district}-indices-"), key, indices)?;
    cooked::store(dir, &format!("{district}-detail-"), key, &detail)?;
    Ok(vertices.len() + indices.len() + detail.len())
}

fn read(dir: &Path, district: &str, key: u64) -> Option<Content> {
    let detail = cooked::load(dir, &format!("{district}-detail-"), key, MAX_DETAIL)?;
    let vertices =
        cooked::load_pod::<Vertex>(dir, &format!("{district}-vertices-"), key, MAX_VERTICES)?;
    let indices = cooked::load_pod::<u32>(dir, &format!("{district}-indices-"), key, MAX_INDICES)?;
    decode_detail(&detail, Mesh { vertices, indices })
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
