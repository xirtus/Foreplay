//! The cooked cave in a file, so that only the first start has to cook it. The name of the file
//! holds a key made of the cook's code, the settings and the hill; a change of any of them asks
//! for another file. The previous variant can still serve a second project.

use super::*;
use std::io::{Error, Read, Result};
use std::mem::size_of_val;
use std::path::{Path, PathBuf};

const MAGIC: u64 = 0x3145_5641_4345_5046; // "FPECAVE1"

/// How the names of a cave's files start.
pub(super) fn name(which: Which) -> &'static str {
    match which {
        Which::Hall => "island-cave-",
        Which::Mine => "island-mine-",
    }
}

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

/// The same recipe selects the latest in-process cook and the disk product.
/// Hash the source grid itself. Sampling a patch can miss the lower corner
/// of a terrain triangle that affects the cut, even when every probe agrees.
pub(super) fn key(lay: &Layout, which: Which, plan: &Plan) -> u64 {
    let mut key = hash(foreplay_caves::cook_id(), include_bytes!("../cave.rs"));
    key = hash(key, include_bytes!("file.rs"));
    key = hash(key, include_bytes!("mine.rs"));
    key = hash(key, include_bytes!("../cliff.rs"));
    key = hash(key, include_bytes!("../layout.rs"));
    key = hash(key, include_bytes!("../mesh.rs"));
    key = hash(key, name(which).as_bytes());
    key = hash(key, format!("{:?} {:?}", plan.spec, plan.lamps).as_bytes());
    let grid = &lay.height;
    key = hash(key, bytemuck::cast_slice(&[grid.nx, grid.nz]));
    key = hash(key, bytemuck::cast_slice(&grid.geometry()));
    hash(key, bytemuck::cast_slice(&grid.data))
}

pub(super) fn path(which: Which, key: u64) -> Option<PathBuf> {
    let dir = folder()?;
    Some(dir.join(format!("{}{key:016x}.bin", name(which))))
}

/// The headings of timber and iron start below zero.
fn shift(aux: f32) -> f32 {
    if aux % KINDS >= TIMBER { 1.0 } else { 0.0 }
}

fn pack(v: &Vertex) -> Packed {
    let share = |x: f32| (x.clamp(0.0, 4.0) * 16383.0).round() as u16;
    Packed {
        pos: v.pos,
        lamp: v.wind,
        normal: v.normal.map(|x| (x.clamp(-1.0, 1.0) * 32767.0).round() as i16),
        share: [share(v.uv[0]), share(v.uv[1]), share(v.color[0]), share(v.color[1]), share(v.color[2]), share(v.color[3] + shift(v.aux)), share(v.ao)],
    }
}

fn unpack(p: &Packed, aux: f32) -> Vertex {
    let s = p.share.map(|x| f32::from(x) / 16383.0);
    Vertex {
        pos: p.pos,
        normal: p.normal.map(|x| f32::from(x) / 32767.0),
        uv: [s[0], s[1]],
        color: [s[2], s[3], s[4], s[5] - shift(aux)],
        mat: mat::CAVE,
        aux,
        wind: p.lamp,
        ao: s[6],
    }
}

fn part(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
    out.resize(out.len().next_multiple_of(8), 0);
}

/// Append the three mesh sections in their original wire format. The only lossy sections are
/// the vertices and their auxiliary values, so those are all the first start needs to unpack.
fn append_mesh(out: &mut Vec<u8>, mesh: &Mesh) -> std::ops::Range<usize> {
    let n = mesh.vertices.len();
    out.extend_from_slice(&((n * size_of::<Packed>()) as u64).to_le_bytes());
    let start = out.len();
    for v in &mesh.vertices {
        out.extend_from_slice(bytemuck::bytes_of(&pack(v)));
    }
    let packed = start..out.len();
    out.resize(out.len().next_multiple_of(8), 0);
    out.extend_from_slice(&(n as u64).to_le_bytes());
    out.extend(mesh.vertices.iter().map(|v| v.aux as u8));
    out.resize(out.len().next_multiple_of(8), 0);
    part(out, bytemuck::cast_slice(&mesh.indices));
    packed
}

fn round_mesh(mesh: &mut Mesh, packed: &[u8]) {
    for (v, bytes) in mesh.vertices.iter_mut().zip(packed.chunks_exact(size_of::<Packed>())) {
        *v = unpack(&bytemuck::pod_read_unaligned(bytes), f32::from(v.aux as u8));
    }
}

pub(super) fn save(path: &Path, name: &str, c: &IslandCave, round: bool) -> Result<()> {
    let mut drawn = c.drawn.lock().map_err(|_| Error::other("the mesh is in use"))?;
    let Some(mesh) = drawn.as_mut() else { return Ok(()) };
    let g = &c.grid;
    let mut out = Vec::with_capacity(
        size_of_val(g.v.as_slice()) + c.hole.open.len() + size_of_val(c.pools.as_slice())
            + c.lamps.len() * 16 + c.balls.len() * 20 + c.sets.len() * 84
            + (size_of::<Packed>() + 1) * mesh.vertices.len()
            + size_of_val(mesh.indices.as_slice()) + 512,
    );
    let mut part = |bytes: &[u8]| part(&mut out, bytes);
    part(bytemuck::cast_slice(&g.n.map(|n| n as u64)));
    part(bytemuck::cast_slice(&[g.origin.x, g.origin.y, g.origin.z, g.h]));
    part(bytemuck::cast_slice(&g.v));
    part(bytemuck::cast_slice(&c.hole.n.map(|n| n as u64)));
    part(bytemuck::cast_slice(&[c.hole.origin[0], c.hole.origin[1], c.hole.cell]));
    part(&c.hole.open.iter().map(|o| u8::from(*o)).collect::<Vec<_>>());
    part(bytemuck::cast_slice(&c.pools));
    part(bytemuck::cast_slice(&c.lamps.iter().map(|l| l.at.extend(l.power).to_array()).collect::<Vec<_>>()));
    part(bytemuck::cast_slice(&c.balls.iter().map(|b| [b.0[0], b.0[1], b.0[2], b.0[3], b.1]).collect::<Vec<_>>()));
    let sets = c.sets.iter().map(|s| {
        let p = |v: Vec3| v.to_array();
        ([p(s.posts[0][0]), p(s.posts[0][1]), p(s.posts[1][0]), p(s.posts[1][1]), p(s.cap[0]), p(s.cap[1])], [s.post_radius, s.cap_radius, 0.0])
    });
    part(bytemuck::cast_slice(&sets.flat_map(|(p, r)| p.into_iter().chain([r])).collect::<Vec<[f32; 3]>>()));
    let packed = append_mesh(&mut out, mesh);
    write(path, name, &out)?;
    if round {
        // The first start gets the same quantization as every later one. No second grid, mesh,
        // file read or checksum. Leave the original untouched if the cache wasn't writable.
        round_mesh(mesh, &out[packed]);
    }
    Ok(())
}

/// Keep the original on-disk header and share atomic publication and
/// revision retention with the other island cooks.
pub(crate) fn write(path: &Path, name: &str, out: &[u8]) -> Result<()> {
    crate::cooked::publish(path, name, MAGIC.to_le_bytes(), || [hash(MAGIC, out)], out)
}

/// What [`write`] was given, if the file is there and whole.
pub(crate) fn read(path: &Path) -> Option<Vec<u8>> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut header = [0u8; 16];
    file.read_exact(&mut header).ok()?;
    if header[..8] != MAGIC.to_le_bytes() {
        return None;
    }
    // Read the payload at offset zero in the final allocation. Several island caches are
    // hundreds of MB and shifting them to strip the 16-byte header touches every page twice.
    let len = usize::try_from(file.metadata().ok()?.len()).ok()?.checked_sub(header.len())?;
    let mut all = Vec::new();
    all.try_reserve_exact(len).ok()?;
    file.read_to_end(&mut all).ok()?;
    (all.len() == len && header[8..] == hash(MAGIC, &all).to_le_bytes()).then_some(all)
}

/// `None` when there is no such file or it is not whole.
pub(super) fn load(path: &Path, spec: &CaveSpec) -> Option<IslandCave> {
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
    let lamps = list::<[f32; 4]>(part()?)?.iter().map(|l| Lamp { at: Vec3::new(l[0], l[1], l[2]), power: l[3] }).collect();
    let balls = list::<[f32; 5]>(part()?)?.iter().map(|b| ([b[0], b[1], b[2], b[3]], b[4])).collect();
    let set = |s: &[[f32; 3]]| {
        let p = |k: usize| Vec3::from(s[k]);
        TimberSet { posts: [[p(0), p(1)], [p(2), p(3)]], cap: [p(4), p(5)], post_radius: s[6][0], cap_radius: s[6][1] }
    };
    let sets = list::<[f32; 3]>(part()?)?.chunks_exact(7).map(set).collect();
    let packed = part()?;
    let aux = part()?;
    let indices: Vec<u32> = list(part()?)?;
    if packed.len() != aux.len().checked_mul(size_of::<Packed>())?
        || grid.n.contains(&0)
        || grid.n.into_iter().try_fold(1usize, usize::checked_mul)? != grid.v.len()
        || hole.n[0].checked_mul(hole.n[1])? != hole.open.len()
        || grid.n[0].checked_mul(grid.n[2])? != pools.len()
        || indices.iter().any(|i| *i as usize >= aux.len())
    {
        return None;
    }
    let vertices = packed.chunks_exact(size_of::<Packed>()).zip(aux)
        .map(|(p, a)| unpack(&bytemuck::pod_read_unaligned(p), f32::from(*a)))
        .collect();
    Some(IslandCave {
        lo: grid.origin,
        hi: grid.point(grid.n[0] - 1, grid.n[1] - 1, grid.n[2] - 1),
        grid,
        hole,
        lamps,
        sets,
        balls,
        spec: spec.clone(),
        pools,
        drawn: Mutex::new(Some(Mesh { vertices, indices })),
    })
}


#[cfg(test)]
#[test]
fn recent_cave_reuse_follows_the_complete_map_and_plan() {
    let mut lay = Layout::with_grid(65, 65, 1.0);
    let plan = Which::Hall.plan(&lay);
    let slot = Mutex::new(None);
    let select = |lay: &Layout, plan: &Plan| Recent::for_key(&slot, key(lay, Which::Hall, plan));
    let original = select(&lay, &plan);
    assert!(Arc::ptr_eq(&original, &select(&lay, &plan)));
    // Change one source height independently of the cave's plan.
    lay.height.data[0] = 0.125;
    let edited = select(&lay, &plan);
    assert!(!Arc::ptr_eq(&original, &edited));
    assert!(Arc::ptr_eq(&edited, &select(&lay, &plan)));
    let mut another = plan;
    another.lamps[0].power += 1.0;
    assert!(!Arc::ptr_eq(&edited, &select(&lay, &another)));
    assert_eq!(Arc::strong_count(&original), 1, "the old map alone owns its revision");
}

#[cfg(test)]
#[test]
fn first_start_keeps_the_file_format_and_vertex_bits() {
    for n in [0, 1, 2, 7, 8, 63, 64, 65] {
        let mut mesh = Mesh {
            vertices: (0..n).map(|i| Vertex {
                pos: [i as f32, -0.0, 1.25],
                normal: [0.123, -0.456, 0.78],
                color: [0.2, 1.2, 0.0, -0.6],
                uv: [0.775, 1.775],
                mat: mat::CAVE,
                aux: i as f32 + 0.25,
                wind: 0.777,
                ao: 0.345,
            }).collect(),
            indices: (0..n).collect(),
        };
        let packed = mesh.vertices.iter().map(pack).collect::<Vec<_>>();
        let aux = mesh.vertices.iter().map(|v| v.aux as u8).collect::<Vec<_>>();
        let mut old = vec![0; 16];
        part(&mut old, bytemuck::cast_slice(&packed));
        part(&mut old, &aux);
        part(&mut old, bytemuck::cast_slice(&mesh.indices));
        let mut out = vec![0; 16];
        let range = append_mesh(&mut out, &mesh);
        assert_eq!(out, old);
        let back = packed.iter().zip(aux).map(|(p, a)| unpack(p, f32::from(a))).collect::<Vec<_>>();
        round_mesh(&mut mesh, &out[range]);
        assert_eq!(bytemuck::cast_slice::<_, u8>(&mesh.vertices), bytemuck::cast_slice::<_, u8>(&back));
    }
}

#[cfg(test)]
#[test]
fn payload_reader_handles_short_truncated_and_damaged_files() {
    let dir = std::env::temp_dir().join(format!("fp-cave-header-{}", std::process::id()));
    let path = dir.join("probe.bin");
    for len in [0, 1, 7, 8, 9, 1024] {
        let data = vec![0x64; len];
        write(&path, "probe", &data).unwrap();
        assert_eq!(read(&path).unwrap(), data);
        let mut bytes = std::fs::read(&path).unwrap();
        for end in [0, 7, 8, 15, bytes.len() - 1] {
            std::fs::write(&path, &bytes[..end]).unwrap();
            assert!(read(&path).is_none());
        }
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(read(&path).is_none());
    }
    std::fs::remove_dir_all(dir).unwrap();
}
