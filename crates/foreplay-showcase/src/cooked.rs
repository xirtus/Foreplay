// SPDX-License-Identifier: GPL-3.0-only
//! Derived island data. Load directly into the final typed allocation.
//! A missing, damaged, oversized or incompatible entry is always a miss.
//! Callers own the input fingerprint and validate domain-specific invariants.

use crate::cave::file::hash;
use bytemuck::Pod;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const MAGIC: [u8; 8] = *b"FPCOOK01";
const HEADER_LEN: usize = 32;
static NEXT: AtomicU64 = AtomicU64::new(0);

// Fold in page order regardless of how many workers this device uses.
fn digest(seed: u64, bytes: &[u8]) -> u64 {
    if bytes.len() < 4 << 20 {
        return hash(seed, bytes);
    }
    let pages: Vec<_> = bytes.chunks(1 << 20).collect();
    let words = crate::workers::each(&pages, |p| hash(seed, p));
    hash(seed ^ bytes.len() as u64, bytemuck::cast_slice(&words))
}

/// One pass over the opaque mesh for ground occupancy, meshlet culling and
/// reflection visibility. Only positions, material IDs and indices enter
/// these computations. Do not use this key to cache shading data.
pub(crate) fn mesh_key(mesh: &crate::mesh::Mesh) -> u64 {
    let pages: Vec<_> = mesh.vertices.chunks(16_384).collect();
    let parts = crate::workers::each(&pages, |p| {
        p.iter().fold(0, |key, v| {
            hash(
                key,
                bytemuck::cast_slice(&[
                    v.pos[0].to_bits(),
                    v.pos[1].to_bits(),
                    v.pos[2].to_bits(),
                    v.mat,
                ]),
            )
        })
    });
    let vertices = hash(mesh.vertices.len() as u64, bytemuck::cast_slice(&parts));
    digest(vertices, bytemuck::cast_slice(&mesh.indices))
}

fn path(dir: &Path, prefix: &str, key: u64) -> PathBuf {
    debug_assert!(prefix.ends_with('-') && !prefix.contains(['/', '\\']));
    dir.join(format!("{prefix}{key:016x}.bin"))
}

fn trace(prefix: &str, action: &str, bytes: usize, start: Instant) {
    eprintln!(
        "{}",
        serde_json::json!({
            "schema": "foreplay.island.cache/1",
            "part": prefix.trim_end_matches('-'), "action": action, "bytes": bytes,
            "elapsed_ms": start.elapsed().as_secs_f64() * 1000.,
        })
    );
}

/// Read only an intact entry for this recipe. The byte budget is checked
/// before the allocation, even if the file header and size agree.
pub(crate) fn load_pod<T: Pod>(
    dir: &Path,
    prefix: &str,
    key: u64,
    max_bytes: usize,
) -> Option<Vec<T>> {
    let began = Instant::now();
    let mut file = File::open(path(dir, prefix, key)).ok()?;
    let meta = file.metadata().ok()?;
    let len = usize::try_from(meta.len()).ok()?.checked_sub(HEADER_LEN)?;
    if !meta.is_file()
        || len > max_bytes
        || size_of::<T>() == 0
        || !len.is_multiple_of(size_of::<T>())
    {
        return None;
    }
    let mut header = [0; HEADER_LEN];
    file.read_exact(&mut header).ok()?;
    if header[..8] != MAGIC
        || header[8..16] != key.to_le_bytes()
        || header[16..24] != (len as u64).to_le_bytes()
    {
        return None;
    }
    let count = len / size_of::<T>();
    // Let the allocator supply zeroed pages. Writing every vertex here
    // before the read would fault the whole district into memory twice.
    let mut data = bytemuck::allocation::try_zeroed_vec::<T>(count).ok()?;
    let bytes = bytemuck::cast_slice_mut(&mut data);
    file.read_exact(bytes).ok()?;
    if header[24..] != digest(hash(key, prefix.as_bytes()), bytes).to_le_bytes() {
        return None;
    }
    trace(prefix, "hit", len, began);
    Some(data)
}

pub(crate) fn load(dir: &Path, prefix: &str, key: u64, max_bytes: usize) -> Option<Vec<u8>> {
    load_pod(dir, prefix, key, max_bytes)
}

pub(crate) fn store(dir: &Path, prefix: &str, key: u64, data: &[u8]) -> std::io::Result<()> {
    let began = Instant::now();
    let fields = || {
        [
            key,
            data.len() as u64,
            digest(hash(key, prefix.as_bytes()), data),
        ]
    };
    publish(&path(dir, prefix, key), prefix, MAGIC, fields, data)?;
    trace(prefix, "stored", data.len(), began);
    Ok(())
}

/// Publish through a private, same-directory file. The original cave format
/// stores its checksum after the magic. Typed products also have a key and
/// size. Neither format needs a second copy of the payload to add a header.
pub(crate) fn publish<const N: usize>(
    path: &Path,
    prefix: &str,
    magic: [u8; 8],
    fields: impl FnOnce() -> [u64; N],
    data: &[u8],
) -> std::io::Result<()> {
    let dir = path
        .parent()
        .ok_or_else(|| std::io::Error::other("no cache folder"))?;
    fs::create_dir_all(dir)?;
    let nonce = NEXT.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}.{}.part", std::process::id(), nonce));
    let mut f = File::create_new(&tmp)?;
    let written = (|| {
        f.write_all(&magic)?;
        // Do not checksum hundreds of MiB for an unwritable cache.
        for field in fields() {
            f.write_all(&field.to_le_bytes())?;
        }
        f.write_all(data)?;
        drop(f);
        fs::rename(&tmp, path)
    })();
    if let Err(e) = written {
        let _ = fs::remove_file(tmp);
        return Err(e);
    }
    prune(dir, prefix, path, magic);
    Ok(())
}

/// Two game projects with different maps can alternate in the same platform
/// cache. Keep one previous revision per product alongside the current one.
/// Check ownership before deleting, even if a file matches the naming rule.
fn prune(dir: &Path, prefix: &str, current: &Path, magic: [u8; 8]) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut others = Vec::new();
    for old in entries.flatten() {
        let name = old.file_name();
        let Some(key) = name
            .to_str()
            .and_then(|s| s.strip_prefix(prefix))
            .and_then(|s| s.strip_suffix(".bin"))
            .filter(|s| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .and_then(|s| u64::from_str_radix(s, 16).ok())
        else {
            continue;
        };
        let path = old.path();
        if path == current || !old.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        let Ok(mut file) = File::open(&path) else {
            continue;
        };
        let mut header = [0; 16];
        if file.read_exact(&mut header).is_err()
            || header[..8] != magic
            || (magic == MAGIC && header[8..] != key.to_le_bytes())
        {
            continue;
        }
        if let Ok(when) = file.metadata().and_then(|m| m.modified()) {
            others.push((when, path));
        }
    }
    others.sort_unstable();
    others.pop();
    for (_, path) in others {
        let _ = fs::remove_file(path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_key_tracks_placement_topology_and_material() {
        let mut mesh = crate::mesh::Mesh {
            vertices: vec![Default::default(); 3],
            indices: vec![0, 1, 2],
        };
        let initial = mesh_key(&mesh);
        mesh.vertices[0].ao = 0.5;
        assert_eq!(initial, mesh_key(&mesh));
        mesh.vertices[0].mat = 3;
        let reassigned = mesh_key(&mesh);
        assert_ne!(initial, reassigned);
        mesh.vertices[1].pos[0] += 0.01;
        let moved = mesh_key(&mesh);
        assert_ne!(moved, reassigned);
        mesh.indices.swap(1, 2);
        assert_ne!(moved, mesh_key(&mesh));
    }

    fn sandbox(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "fp-cook-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn bounded_typed_cache_rejects_wrong_recipes_and_corruption() {
        let d = sandbox("check");
        let name = "part-";
        let a = [1_u32, 2, 3, 4];
        let bytes = bytemuck::cast_slice(&a);
        store(&d, name, 7, bytes).unwrap();
        assert_eq!(load_pod::<u32>(&d, name, 7, 16).unwrap(), a);
        assert!(load(&d, name, 7, 15).is_none());
        assert!(load_pod::<[u32; 3]>(&d, name, 7, 16).is_none());
        let p = path(&d, name, 7);
        fs::copy(&p, path(&d, name, 8)).unwrap();
        assert!(load(&d, name, 8, 16).is_none());
        fs::copy(&p, path(&d, "other-", 7)).unwrap();
        assert!(load(&d, "other-", 7, 16).is_none());
        let mut raw = fs::read(&p).unwrap();
        raw[HEADER_LEN] ^= 1;
        fs::write(&p, &raw).unwrap();
        assert!(load(&d, name, 7, 16).is_none());
        fs::write(&p, &raw[..HEADER_LEN - 1]).unwrap();
        assert!(load(&d, name, 7, 16).is_none());
        store(&d, name, 7, bytes).unwrap();
        assert_eq!(load(&d, name, 7, 16).unwrap(), bytes);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn distinct_projects_can_share_the_cache_without_evicting_each_other() {
        let dir = sandbox("projects");
        std::thread::scope(|scope| {
            let dir = &dir;
            for key in [3u64, 6] {
                scope.spawn(move || store(dir, "map-", key, &key.to_le_bytes()).unwrap());
            }
        });
        for key in [3u64, 6] {
            assert_eq!(load(&dir, "map-", key, 8).unwrap(), key.to_le_bytes());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn legacy_writers_keep_two_maps_and_never_prune_other_formats() {
        use crate::cave::file;
        let d = sandbox("legacy");
        let prefix = "island-cave-";
        let entry = |key| path(&d, prefix, key);
        store(&d, prefix, 4, b"other format").unwrap();
        fs::write(d.join("island-cave-archive.bin"), b"archive").unwrap();
        file::write(&entry(1), prefix, b"old map").unwrap();
        file::write(&entry(2), prefix, b"other map").unwrap();
        assert_eq!(file::read(&entry(1)).unwrap(), b"old map");
        assert_eq!(file::read(&entry(2)).unwrap(), b"other map");
        std::thread::scope(|s| {
            for n in 1..=4 {
                let dest = entry(3);
                s.spawn(move || file::write(&dest, prefix, &[n; 2048]).unwrap());
            }
        });
        let data = file::read(&entry(3)).unwrap();
        assert_eq!(data, vec![data[0]; 2048]);
        assert_eq!(
            usize::from(entry(1).exists()) + usize::from(entry(2).exists()),
            1
        );
        assert_eq!(load(&d, prefix, 4, 16).unwrap(), b"other format");
        assert_eq!(
            fs::read(d.join("island-cave-archive.bin")).unwrap(),
            b"archive"
        );
        assert_eq!(fs::read_dir(&d).unwrap().count(), 4);
        fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn simultaneous_writers_publish_whole_entries_and_prune_narrowly() {
        let d = sandbox("publish");
        let prefix = "island-test-";
        let keep = d.join("island-test-not-a-key.bin");
        fs::write(&keep, "keep me").unwrap();
        let foreign = path(&d, prefix, 101);
        fs::write(&foreign, [0u8; HEADER_LEN]).unwrap();
        store(&d, prefix, 1, b"old").unwrap();
        File::options()
            .write(true)
            .open(path(&d, prefix, 1))
            .unwrap()
            .set_modified(std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(86400))
            .unwrap();
        store(&d, prefix, 7, b"second map").unwrap();
        assert!(load(&d, prefix, 1, 3).is_some());
        store(&d, "island-test-b-", 1, b"other").unwrap();
        std::thread::scope(|s| {
            for i in 0..4 {
                let dir = &d;
                s.spawn(move || store(dir, prefix, 2, &[i; 2048]).unwrap());
            }
        });
        let data = load(&d, prefix, 2, 2048).unwrap();
        assert_eq!(data, vec![data[0]; 2048]);
        assert_eq!(fs::read(keep).unwrap(), b"keep me");
        assert_eq!(load(&d, "island-test-b-", 1, 100).unwrap(), b"other");
        assert!(!path(&d, prefix, 1).exists());
        assert_eq!(load(&d, prefix, 7, 100).unwrap(), b"second map");
        assert_eq!(fs::read(&foreign).unwrap(), [0u8; HEADER_LEN]);
        assert_eq!(fs::read_dir(&d).unwrap().count(), 5);
        fs::remove_dir_all(d).unwrap();
    }
}
