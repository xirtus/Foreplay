// SPDX-License-Identifier: MPL-2.0
//! The laid-out island on disk, so that it opens again in seconds.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use bytemuck::{Pod, Zeroable};
use foreplay_tessera_scatter::{ScatterInstance, ScatterLod, ScatterPrototype, ScatterVertex};

use crate::house::Scene;
use crate::render::Res;

const MARK: u64 = u64::from_le_bytes(*b"isla  01");

fn put<T: Pod>(f: &mut impl Write, x: &[T]) -> Res<()> {
    f.write_all(&(x.len() as u64).to_le_bytes())?;
    Ok(f.write_all(bytemuck::cast_slice(x))?)
}

fn number(f: &mut impl Read) -> Res<u64> {
    let mut b = [0; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn get<T: Pod + Zeroable>(f: &mut impl Read, most: u64) -> Res<Vec<T>> {
    let n = number(f)?;
    if n.saturating_mul(size_of::<T>() as u64) > most {
        return Err("the kept island is damaged".into());
    }
    let mut v = vec![T::zeroed(); n as usize];
    f.read_exact(bytemuck::cast_slice_mut(&mut v))?;
    Ok(v)
}

/// Writes the scene; `made_by` tells one version of the program from another.
pub fn save(s: &Scene, to: &Path, made_by: u64) -> Res<()> {
    let mut f = BufWriter::new(File::create(to)?);
    put(&mut f, &[MARK, made_by, s.protos.len() as u64])?;
    put(&mut f, &s.instances)?;
    for p in &s.protos {
        put(&mut f, &[p.material, u32::from(p.two_sided), p.lods.len() as u32])?;
        for l in &p.lods {
            put(&mut f, &[l.min_px])?;
            put(&mut f, &l.vertices)?;
            put(&mut f, &l.indices)?;
        }
    }
    Ok(f.flush()?)
}

/// Reads it back; `None` when another version of the program wrote it.
pub fn load(from: &Path, made_by: u64) -> Res<Option<Scene>> {
    let file = File::open(from)?;
    let most = file.metadata()?.len();
    let mut f = BufReader::new(file);
    let head: Vec<u64> = get(&mut f, most)?;
    if head.len() != 3 || head[0] != MARK || head[1] != made_by {
        return Ok(None);
    }
    let mut s = Scene::default();
    s.instances = get::<ScatterInstance>(&mut f, most)?;
    for _ in 0..head[2] {
        let own: Vec<u32> = get(&mut f, most)?;
        let &[material, two_sided, levels] = own.as_slice() else { return Err("the kept island is damaged".into()) };
        let lods = (0..levels)
            .map(|_| {
                let min_px = get::<f32>(&mut f, most)?.first().copied().unwrap_or_default();
                Ok(ScatterLod { min_px, vertices: get::<ScatterVertex>(&mut f, most)?, indices: get(&mut f, most)? })
            })
            .collect::<Res<Vec<_>>>()?;
        s.protos.push(ScatterPrototype { lods, material, two_sided: two_sided != 0 });
    }
    Ok(Some(s))
}
