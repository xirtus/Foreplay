//! The cooked cave in a file, so that only the first start has to cook it. The name of the file
//! holds a key made of the cook's code, the settings and the hill; a change of any of them asks
//! for another file, and saving that one removes the old one.

use super::*;
use std::io::{Error, Result, Write};
use std::path::{Path, PathBuf};

const MAGIC: u64 = 0x3145_5641_4345_5046; // "FPECAVE1"
const NAME: &str = "island-cave-";

/// One vertex of the file. The colours and shares lie in 0..4, in steps far below what shows.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Packed {
    pos: [f32; 3],
    lamp: f32,
    normal: [i16; 3],
    share: [u16; 7],
}

pub(crate) fn hash(seed: u64, bytes: &[u8]) -> u64 {
    let step = |h: u64, w: u64| (h ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    let words = bytes.chunks_exact(8);
    let rest = words.remainder().iter().fold(1u64, |w, b| w << 8 | u64::from(*b));
    step(words.fold(seed, |h, w| step(h, u64::from_le_bytes(w.try_into().unwrap()))), rest)
}

/// The folder for cooked files. `FP_CACHE_DIR` names another one; there is none without a home.
pub(crate) fn folder() -> Option<PathBuf> {
    let var = |n: &str| std::env::var_os(n).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("FP_CACHE_DIR").or_else(|| {
        let own = if cfg!(target_os = "macos") {
            var("HOME").map(|h| h.join("Library/Caches"))
        } else if cfg!(windows) {
            var("LOCALAPPDATA")
        } else {
            var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
        };
        own.map(|d| d.join("foreplay"))
    })
}

/// Where this cave is kept.
pub fn path(lay: &Layout, spec: &CaveSpec, lamps: &[Lamp]) -> Option<PathBuf> {
    let dir = folder()?;
    let mut key = hash(foreplay_caves::cook_id(), include_bytes!("../cave.rs"));
    key = hash(key, include_bytes!("file.rs"));
    key = hash(key, format!("{spec:?} {lamps:?}").as_bytes());
    // the hill over and around it
    for j in -60..=140 {
        for i in -80..=80 {
            let q = lay.cave.at(j as f32 * 0.5, i as f32 * 0.5);
            key = hash(key, &crate::cliff::h_render(lay, q.x, q.y).to_le_bytes());
        }
    }
    Some(dir.join(format!("{NAME}{key:016x}.bin")))
}

fn pack(v: &Vertex) -> Packed {
    let share = |x: f32| (x.clamp(0.0, 4.0) * 16383.0).round() as u16;
    Packed {
        pos: v.pos,
        lamp: v.wind,
        normal: v.normal.map(|x| (x.clamp(-1.0, 1.0) * 32767.0).round() as i16),
        share: [share(v.uv[0]), share(v.uv[1]), share(v.color[0]), share(v.color[1]), share(v.color[2]), share(v.color[3]), share(v.ao)],
    }
}

fn unpack(p: &Packed, aux: f32) -> Vertex {
    let s = p.share.map(|x| f32::from(x) / 16383.0);
    Vertex {
        pos: p.pos,
        normal: p.normal.map(|x| f32::from(x) / 32767.0),
        uv: [s[0], s[1]],
        color: [s[2], s[3], s[4], s[5]],
        mat: mat::CAVE,
        aux,
        wind: p.lamp,
        ao: s[6],
    }
}

pub fn save(path: &Path, c: &IslandCave) -> Result<()> {
    let drawn = c.drawn.lock().map_err(|_| Error::other("the mesh is in use"))?;
    let Some(mesh) = drawn.as_ref() else { return Ok(()) };
    let mut out: Vec<u8> = Vec::new();
    let mut part = |bytes: &[u8]| {
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
        out.resize(out.len().next_multiple_of(8), 0);
    };
    let g = &c.grid;
    part(bytemuck::cast_slice(&g.n.map(|n| n as u64)));
    part(bytemuck::cast_slice(&[g.origin.x, g.origin.y, g.origin.z, g.h]));
    part(bytemuck::cast_slice(&g.v));
    part(bytemuck::cast_slice(&c.hole.n.map(|n| n as u64)));
    part(bytemuck::cast_slice(&[c.hole.origin[0], c.hole.origin[1], c.hole.cell]));
    part(&c.hole.open.iter().map(|o| u8::from(*o)).collect::<Vec<_>>());
    part(bytemuck::cast_slice(&c.pools));
    part(c.sky_src.as_bytes());
    part(bytemuck::cast_slice(&mesh.vertices.iter().map(pack).collect::<Vec<_>>()));
    part(&mesh.vertices.iter().map(|v| v.aux as u8).collect::<Vec<_>>());
    part(bytemuck::cast_slice(&mesh.indices));
    write(path, NAME, &out)
}

/// Write a cooked file and remove the ones it replaces, whose names also start with `name`.
pub(crate) fn write(path: &Path, name: &str, out: &[u8]) -> Result<()> {
    let dir = path.parent().ok_or_else(|| Error::other("no folder"))?;
    std::fs::create_dir_all(dir)?;
    // whole or not at all, also when two games start at once
    let half = path.with_extension(format!("{}.part", std::process::id()));
    let written = std::fs::File::create(&half).and_then(|mut f| {
        f.write_all(&MAGIC.to_le_bytes())?;
        f.write_all(&hash(MAGIC, out).to_le_bytes())?;
        f.write_all(out)
    });
    if let Err(e) = written.and_then(|()| std::fs::rename(&half, path)) {
        let _ = std::fs::remove_file(&half);
        return Err(e);
    }
    // the ones it replaces
    for old in std::fs::read_dir(dir)?.flatten() {
        let its = old.file_name().to_string_lossy().into_owned();
        if its.starts_with(name) && its.ends_with(".bin") && old.path() != path {
            let _ = std::fs::remove_file(old.path());
        }
    }
    Ok(())
}

/// What [`write`] was given, if the file is there and whole.
pub(crate) fn read(path: &Path) -> Option<Vec<u8>> {
    let mut all = std::fs::read(path).ok()?;
    let word = |at: usize| all.get(at..at + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    if word(0)? != MAGIC || word(8)? != hash(MAGIC, &all[16..]) {
        return None;
    }
    all.drain(..16);
    Some(all)
}

/// `None` when there is no such file or it is not whole.
pub fn load(path: &Path, spec: &CaveSpec, lamps: &[Lamp]) -> Option<IslandCave> {
    let all = read(path)?;
    let word = |at: usize| all.get(at..at + 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    let mut at = 0;
    let mut part = || {
        let len = word(at)? as usize;
        let bytes = all.get(at + 8..(at + 8).checked_add(len)?)?;
        at = (at + 8 + len).next_multiple_of(8);
        Some(bytes)
    };
    fn list<T: bytemuck::Pod>(b: &[u8]) -> Option<Vec<T>> {
        (b.len() % size_of::<T>() == 0).then(|| bytemuck::pod_collect_to_vec(b))
    }
    let n: [u64; 3] = list(part()?)?.try_into().ok()?;
    let o: [f32; 4] = list(part()?)?.try_into().ok()?;
    let grid = Grid { n: n.map(|n| n as usize), origin: Vec3::new(o[0], o[1], o[2]), h: o[3], v: list(part()?)? };
    let hn: [u64; 2] = list(part()?)?.try_into().ok()?;
    let ho: [f32; 3] = list(part()?)?.try_into().ok()?;
    let hole = Hole { origin: [ho[0], ho[1]], cell: ho[2], n: hn.map(|n| n as usize), open: part()?.iter().map(|b| *b != 0).collect() };
    let pools: Vec<f32> = list(part()?)?;
    let sky_src = String::from_utf8(part()?.to_vec()).ok()?;
    let packed: Vec<Packed> = list(part()?)?;
    let aux = part()?;
    let indices: Vec<u32> = list(part()?)?;
    let vertices: Vec<Vertex> = packed.iter().zip(aux).map(|(p, a)| unpack(p, f32::from(*a))).collect();
    Some(IslandCave {
        lo: grid.origin,
        hi: grid.point(grid.n[0] - 1, grid.n[1] - 1, grid.n[2] - 1),
        grid,
        hole,
        lamps: lamps.to_vec(),
        spec: spec.clone(),
        sky_src,
        pools,
        drawn: Mutex::new(Some(Mesh { vertices, indices })),
    })
}
