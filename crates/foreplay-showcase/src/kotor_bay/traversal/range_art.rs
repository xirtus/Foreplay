//! Mount existing Fernbank static weapon cooks and align their view grips.

use crate::mesh::{Mesh, Paint, mat};
use crate::play::combat::models::{WeaponModel, WeaponPiece, measure};
use crate::play::combat::range::{Plate, Range};
use crate::play::combat::weapons::WeaponKind;
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::WorldQuery;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) fn cook_root() -> Option<PathBuf> {
    let root = std::env::var_os("FP_KOTOR_RANGE_ASSETS")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::kotor_assets::asset_root().join("range"));
    root.is_dir().then_some(root)
}

/// Choose clear sightlines across a small empty exercise site. Plate bases
/// come from the same collision query as the player's feet.
pub(super) fn course(world: &dyn WorldQuery, anchor: Vec3) -> Range {
    let mut best = Range {
        stand: anchor,
        plates: Vec::new(),
        ..Range::default()
    };
    let mut score = f32::NEG_INFINITY;
    for shift in [
        Vec3::ZERO,
        Vec3::X * 5.0,
        Vec3::Z * 5.0,
        -Vec3::X * 5.0,
        -Vec3::Z * 5.0,
    ] {
        let p = anchor + shift;
        let stand = floor(world, p);
        let eye = stand + Vec3::Y * 1.57;
        if world.blocked(stand, 0.5) || world.water_at(stand + Vec3::Y * 0.35, 0.0).is_some() {
            continue;
        }
        for bearing in 0..32 {
            let yaw = bearing as f32 * std::f32::consts::TAU / 32.0;
            let direction = Vec3::new(yaw.sin(), 0.0, yaw.cos());
            let across = Vec3::new(direction.z, 0.0, -direction.x);
            let plates: Vec<_> = [10.0, 17.0, 25.0, 34.0, 46.0]
                .into_iter()
                .enumerate()
                .filter_map(|(i, distance)| {
                    let offset = [0.0, -2.2, 2.6, -3.5, 4.3][i];
                    let base = floor(world, stand + direction * distance + across * offset);
                    let height = base.y - stand.y;
                    let center = base + Vec3::Y * 0.63;
                    if !(-4.0..=2.7).contains(&height)
                        || world.blocked(base, 0.30)
                        || world.water_at(base, 0.0).is_some()
                        || !(1..48).all(|s| !world.solid(eye.lerp(center, s as f32 / 48.0)))
                    {
                        return None;
                    }
                    let rail = if i == 4
                        && [-1.4, 1.4].into_iter().all(|n| {
                            let end = floor(world, base + across * n);
                            (end.y - base.y).abs() < 0.20 && !world.blocked(end, 0.32)
                        }) {
                        1.4
                    } else {
                        0.0
                    };
                    Some(Plate {
                        base,
                        yaw: yaw + std::f32::consts::PI,
                        angle: 0.0,
                        rate: 0.0,
                        hits: 0,
                        rail,
                        rail_phase: 0.0,
                        distance,
                    })
                })
                .collect();
            let mark = plates.len() as f32 * 15.0
                + plates.iter().map(|p| p.distance).sum::<f32>() * 0.015
                - shift.length() * 0.20;
            if mark > score {
                score = mark;
                best = Range {
                    stand,
                    plates,
                    ..Range::default()
                };
            }
        }
    }
    best
}

fn floor(world: &dyn WorldQuery, p: Vec3) -> Vec3 {
    Vec3::new(p.x, world.height(p.x, p.z), p.z)
}

pub(super) fn mount(root: &Path, kind: WeaponKind) -> Result<Arc<WeaponModel>, String> {
    let (stem, length, right, fwd) = match kind {
        WeaponKind::Rifle => ("voyager_urgi_carbine", 0.96, -Vec3::X, Vec3::Y),
        WeaponKind::Shotgun => ("voyager_benelli_shotgun", 1.01, -Vec3::X, Vec3::Y),
        WeaponKind::Sniper => ("voyager_sniper_rifle", 1.20, Vec3::Y, Vec3::X),
        _ => return Err("No cooked range model for this slot".into()),
    };
    let path = root.join(format!("{stem}.fpa"));
    let bytes = std::fs::read(&path).map_err(|err| format!("{}: {err}", path.display()))?;
    let skin = StaticFpa::read(&bytes)
        .ok_or_else(|| format!("Invalid static weapon cook at {}", path.display()))?;
    let basis = |p: Vec3| Vec3::new(p.dot(right), p.z, p.dot(fwd));
    let mut positions: Vec<_> = skin
        .vertices
        .chunks_exact(64)
        .map(|row| basis(vector(row)))
        .collect();
    if positions.iter().any(|p| !p.is_finite()) {
        return Err("Weapon cook has nonfinite vertices".into());
    }
    let (lo, hi) = positions
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), pt| {
            (min.min(pt.z), max.max(pt.z))
        });
    if hi - lo < 0.01 {
        return Err("Weapon cook has an empty grip frame".into());
    }
    for p in &mut positions {
        *p *= length / (hi - lo);
    }
    let (palm, geo) = measure(&positions);
    let mut whole = Mesh::new();
    for (row, position) in skin.vertices.chunks_exact(64).zip(positions) {
        let normal = basis(vector(&row[12..]));
        whole.vertex(
            position - palm,
            normal,
            Vec2::new(number(&row[24..]), number(&row[28..])),
            &Paint::new(mat::METAL, [0.29, 0.31, 0.30]),
        );
    }
    let mut tp = Vec::new();
    let mut fp = Vec::new();
    let mut start = 0;
    for (part, count) in skin.parts.into_iter().enumerate() {
        let indices: Vec<_> = skin.indices[start..start + count * 4]
            .chunks_exact(4)
            .map(integer)
            .collect();
        start += count * 4;
        if indices.iter().any(|&i| i as usize >= whole.vertices.len()) {
            return Err("Weapon cook has an invalid surface index".into());
        }
        let albedo_path = if part == 0 {
            root.join(format!("{stem}_albedo.png"))
        } else {
            root.join(format!("{stem}_mat{part}_albedo.png"))
        };
        let albedo = image::open(&albedo_path)
            .ok()
            .map(|a| Arc::new(a.to_rgba8()));
        let mut mesh = compact_section(&whole, &indices, albedo.is_some(), part);
        let actual_normal = |mesh: &Mesh, i: &[u32]| {
            let [a, b, c] = [i[0], i[1], i[2]].map(|v| mesh.vertices[v as usize]);
            (Vec3::from_array(b.pos) - Vec3::from_array(a.pos))
                .cross(Vec3::from_array(c.pos) - Vec3::from_array(a.pos))
                .dot(
                    Vec3::from_array(a.normal)
                        + Vec3::from_array(b.normal)
                        + Vec3::from_array(c.normal),
                )
        };
        let facing: f32 = mesh
            .indices
            .chunks_exact(3)
            .map(|i| actual_normal(&mesh, i))
            .sum();
        if facing < 0.0 {
            flip(&mut mesh);
        }
        let mut mirror = mesh.clone();
        for v in &mut mirror.vertices {
            v.pos[0] = -v.pos[0];
            v.normal[0] = -v.normal[0];
        }
        flip(&mut mirror);
        let piece = |mesh| WeaponPiece {
            mesh: Arc::new(mesh),
            albedo: albedo.clone(),
            normal: None,
            metal_rough: None,
            blend: false,
        };
        tp.push(piece(mesh));
        fp.push(piece(mirror));
    }
    let triangles = tp.iter().map(|p| p.mesh.triangle_count()).sum();
    Ok(Arc::new(WeaponModel {
        file: stem,
        tp,
        fp,
        geo,
        length,
        triangles,
    }))
}

fn compact_section(whole: &Mesh, indices: &[u32], textured: bool, part: usize) -> Mesh {
    let mut remap = vec![u32::MAX; whole.vertices.len()];
    let mut mesh = Mesh::new();
    for &index in indices {
        let dst = &mut remap[index as usize];
        if *dst == u32::MAX {
            *dst = mesh.vertices.len() as u32;
            let mut vertex = whole.vertices[index as usize];
            if textured {
                vertex.mat = mat::GLOSS_PAINT;
                vertex.color = [1.0; 4];
                vertex.aux = 0.37;
                vertex.wind = 0.43;
            } else {
                let tone = [0.24, 0.33, 0.40, 0.28][part % 4];
                vertex.color = [tone, tone * 0.98, tone * 0.97, 1.0];
            }
            mesh.vertices.push(vertex);
        }
        mesh.indices.push(*dst);
    }
    mesh
}

fn flip(mesh: &mut Mesh) {
    for tri in mesh.indices.chunks_exact_mut(3) {
        tri.swap(1, 2);
    }
}

struct StaticFpa<'a> {
    vertices: &'a [u8],
    indices: &'a [u8],
    parts: Vec<usize>,
}

impl<'a> StaticFpa<'a> {
    fn read(mut bytes: &'a [u8]) -> Option<Self> {
        if take(&mut bytes, 8)? != b"FPSKIN01" {
            return None;
        }
        let joints = integer(take(&mut bytes, 4)?) as usize;
        let vertices = integer(take(&mut bytes, 4)?) as usize;
        let indices = integer(take(&mut bytes, 4)?) as usize;
        let parts = integer(take(&mut bytes, 4)?) as usize;
        if joints != 1 || !(1..=256).contains(&parts) || vertices > 1_000_000 || indices > 6_000_000
        {
            return None;
        }
        take(&mut bytes, 44)?;
        let len = u16::from_le_bytes(take(&mut bytes, 2)?.try_into().ok()?) as usize;
        take(&mut bytes, len)?;
        let mut sizes = Vec::with_capacity(parts);
        for _ in 0..parts {
            take(&mut bytes, 4)?;
            let size = integer(take(&mut bytes, 4)?) as usize;
            if size == 0 || !size.is_multiple_of(3) || size > indices {
                return None;
            }
            sizes.push(size);
        }
        if sizes.iter().sum::<usize>() != indices {
            return None;
        }
        let vertices = take(&mut bytes, vertices * 64)?;
        let indices = take(&mut bytes, indices * 4)?;
        bytes.is_empty().then_some(Self {
            vertices,
            indices,
            parts: sizes,
        })
    }
}

fn take<'a>(bytes: &mut &'a [u8], len: usize) -> Option<&'a [u8]> {
    let (front, rest) = bytes.split_at_checked(len)?;
    *bytes = rest;
    Some(front)
}

fn integer(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().expect("four-byte cook field"))
}

fn number(bytes: &[u8]) -> f32 {
    f32::from_bits(integer(bytes))
}

fn vector(bytes: &[u8]) -> Vec3 {
    Vec3::new(number(bytes), number(&bytes[4..]), number(&bytes[8..]))
}
