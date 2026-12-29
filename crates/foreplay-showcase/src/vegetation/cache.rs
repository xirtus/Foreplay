// SPDX-License-Identifier: GPL-3.0-only
//! Preserve the exact input to railway clearing, flora extraction and animation.
//! The atlas is shared across islands. Scatter and mesh data belong to a site.

use super::{ATLAS_ROWS, CPX, blades_on, groundcover_on};
use crate::cave::file;
use crate::cooked;
use crate::layout::Layout;
use crate::mesh::{Content, Instance, InstancedSet, Mesh, Vertex};
use crate::scene::{read_district, write_district};
use std::io;
use std::path::Path;

// Keep temporary encoding and decoding buffers small. A single large tree and
// all its LODs stay together, subject to the district codec's own byte limit.
const TARGET: usize = 48 << 20;
const MAX_SHARDS: usize = 48;
const MAX_BYTES: usize = 1536 << 20;

fn recipe(site: u64) -> u64 {
    let key = file::hash(site, env!("FP_VEGETATION_COOK_ID").as_bytes());
    file::hash(key, include_bytes!("cache.rs"))
}

fn vegetation_key(site: u64, lay: &Layout) -> u64 {
    // The district key already covers the baked terrain, clearings, rivers,
    // roads, towns, and the codec. Add every other input to vegetation::build.
    let key = file::hash(recipe(site), include_bytes!("../grounds.rs"));
    let key = file::hash(key, &[u8::from(blades_on()), u8::from(groundcover_on())]);
    let key = file::hash(key, bytemuck::cast_slice(&lay.ecology));
    let features = (
        &lay.tunnel,
        &lay.sea_stacks,
        &lay.crawl_rocks,
        lay.lake_center,
        lay.pool_center,
        lay.pool_radius,
        lay.pitch,
        lay.rink,
        lay.court,
    );
    let mut key = file::hash(key, format!("{features:?}").as_bytes());
    // Hash the actual lip, scree, ledges and overhangs without formatting a
    // float string for every sample along the escarpment.
    for c in &lay.cliff.cols {
        key = file::hash(key, bytemuck::bytes_of(&[c.x, c.z_bot, c.h_top, c.h_bot]));
        for p in &c.pts {
            key = file::hash(key, bytemuck::bytes_of(&p.to_array()));
        }
        key = file::hash(key, bytemuck::cast_slice(&c.disp));
    }
    key
}

pub(crate) fn cached(
    dir: &Path,
    trail: bool,
    site: u64,
    lay: &Layout,
    make: impl FnOnce() -> Content,
) -> Content {
    let district = if trail {
        "trail-vegetation"
    } else {
        "fernbank-vegetation"
    };
    let key = vegetation_key(site, lay);
    if let Some(found) = restore(dir, district, key) {
        crate::load_log::note(&format!(
            "[vegetation] {district} restored ({} sets)",
            found.instanced.len()
        ));
        return found;
    }
    let mut made = make();
    match keep(dir, district, key, &mut made, TARGET) {
        Ok(bytes) => {
            crate::load_log::note(&format!("[vegetation] {district} cooked ({bytes} bytes)"))
        }
        Err(e) => crate::load_log::note(&format!("[vegetation] {district} not kept: {e}")),
    }
    made
}

fn footprint(set: &InstancedSet) -> usize {
    let mesh =
        |m: &Mesh| m.vertices.len() * size_of::<Vertex>() + m.indices.len() * size_of::<u32>();
    mesh(&set.mesh)
        + set.far.iter().map(|(_, m)| mesh(m)).sum::<usize>()
        + set.instances.len() * size_of::<Instance>()
}

fn static_sets(content: &Content) -> bool {
    [&content.opaque, &content.glass]
        .iter()
        .all(|m| m.vertices.is_empty() && m.indices.is_empty())
        && !content.instanced.is_empty()
        && content
            .instanced
            .iter()
            .all(|s| !s.instances.is_empty() && s.swim.is_empty())
}

/// Publish the index only once all groups are intact. Return every prototype
/// to its original slot even when a disk write fails, without cloning meshes.
fn keep(
    dir: &Path,
    district: &str,
    key: u64,
    made: &mut Content,
    target: usize,
) -> io::Result<usize> {
    if !static_sets(made) {
        return Err(io::Error::other("expected static vegetation sets"));
    }
    let mut remaining = made.instanced.as_mut_slice();
    let mut counts = Vec::<u32>::new();
    let mut total = 0;
    while !remaining.is_empty() {
        let mut n = 0;
        let mut size = 0;
        for set in remaining.iter() {
            let bytes = footprint(set);
            if n > 0 && size + bytes > target {
                break;
            }
            n += 1;
            size += bytes;
        }
        if counts.len() >= MAX_SHARDS || size + total > MAX_BYTES {
            return Err(io::Error::other("vegetation over cache budget"));
        }
        let (group, tail) = remaining.split_at_mut(n);
        let mut batch = Content {
            instanced: group.iter_mut().map(std::mem::take).collect(),
            ..Content::default()
        };
        let part = format!("{district}-{}", counts.len());
        let written = write_district(dir, &part, key, &batch);
        group.swap_with_slice(&mut batch.instanced);
        total += written?;
        counts.push(n as u32);
        remaining = tail;
    }
    cooked::store(
        dir,
        &format!("{district}-index-"),
        key,
        bytemuck::cast_slice(&counts),
    )?;
    Ok(total)
}

fn restore(dir: &Path, district: &str, key: u64) -> Option<Content> {
    let counts = cooked::load_pod::<u32>(dir, &format!("{district}-index-"), key, MAX_SHARDS * 4)?;
    if counts.is_empty() {
        return None;
    }
    let mut content = Content::default();
    let mut total = 0;
    for (number, count) in counts.into_iter().enumerate() {
        let mut batch = read_district(dir, &format!("{district}-{number}"), key)?;
        if batch.instanced.len() != count as usize || !static_sets(&batch) {
            return None;
        }
        total += batch.instanced.iter().map(footprint).sum::<usize>();
        if total > MAX_BYTES {
            return None;
        }
        content.instanced.append(&mut batch.instanced);
    }
    Some(content)
}

pub(super) fn atlas(paint: impl FnOnce() -> image::RgbaImage) -> image::RgbaImage {
    let Some(dir) =
        file::folder().filter(|_| !cfg!(test) || std::env::var_os("FP_CACHE_DIR").is_some())
    else {
        return paint();
    };
    const PREFIX: &str = "island-foliage-atlas-";
    let key = recipe(0);
    let (width, height) = (4 * CPX as u32, ATLAS_ROWS * CPX as u32);
    let bytes = (width * height * 4) as usize;
    if let Some(pixels) = cooked::load(&dir, PREFIX, key, bytes)
        && let Some(image) = image::RgbaImage::from_raw(width, height, pixels)
    {
        return image;
    }
    let img = paint();
    if let Err(e) = cooked::store(&dir, PREFIX, key, img.as_raw()) {
        crate::load_log::note(&format!("[vegetation] foliage atlas not kept: {e}"));
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Vec2, Vec3};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample() -> Content {
        let mesh = Mesh {
            vertices: vec![
                Vertex {
                    wind: 0.32,
                    ao: 0.73,
                    aux: 7.,
                    ..Vertex::default()
                };
                3
            ],
            indices: vec![2, 0, 1],
        };
        let mut content = Content::default();
        for name in ["oak", "kelp", "pebble"] {
            content.instanced.push(InstancedSet {
                name: name.into(),
                mesh: mesh.clone(),
                casts_shadow: name != "kelp",
                far: vec![(27.25, mesh.clone()), (175., Mesh::default())],
                instances: vec![Instance {
                    pos: Vec3::new(8.75, -10., 0.07),
                    yaw: -1.32,
                    phase: if name == "pebble" { 106.5 } else { 0.95 },
                    scale: Vec3::new(0.75, 1.2, 1.1),
                    tint: [0.91, 0.81, 0.7],
                    tilt: Vec2::new(0.11, -0.22),
                }],
                ..InstancedSet::default()
            });
        }
        content
    }

    #[test]
    fn vegetation_cache_restores_order_wind_lods_and_requires_all_shards() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("fp-vegetation-{}-{nonce}", std::process::id()));
        let mut made = sample();
        let wanted = format!("{made:?}");
        let key = 42;
        keep(&dir, "island", key, &mut made, 1).unwrap();
        assert_eq!(format!("{made:?}"), wanted);
        assert!(restore(&dir, "island", key + 1).is_none());
        let warm = restore(&dir, "island", key).unwrap();
        assert_eq!(format!("{warm:?}"), wanted);

        let middle = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .find(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("island-1-detail-")
            })
            .unwrap();
        fs::write(middle.path(), b"partial").unwrap();
        assert!(restore(&dir, "island", key).is_none());

        // An unwritable cache must still deliver the whole original scene.
        let blocked = dir.join("blocked");
        fs::write(&blocked, b"not a folder").unwrap();
        assert!(keep(&blocked, "island", key, &mut made, 1).is_err());
        assert_eq!(format!("{made:?}"), wanted);
        fs::remove_dir_all(dir).unwrap();
    }
}
