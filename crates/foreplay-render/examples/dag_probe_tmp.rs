use bevy_math::Vec3;
use foreplay_render::nanite_cluster_gpu::ClusterDagBuilder;
use std::time::Instant;

fn rock(
    stacks: usize,
    slices: usize,
    radius: f32,
) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    let mut positions = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut normals = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut uvs = Vec::with_capacity((stacks + 1) * (slices + 1));
    let mut indices = Vec::with_capacity(stacks * slices * 6);
    let rock_radius = |dir: Vec3| -> f32 {
        let n1 = (dir.x * 3.1 + dir.y * 2.3).sin() * (dir.z * 2.7).cos();
        let n2 = (dir.y * 6.7 - dir.z * 5.3).sin() * 0.35;
        radius * (1.0 + 0.14 * n1 + 0.05 * n2)
    };
    for iy in 0..=stacks {
        let v = iy as f32 / stacks as f32;
        let theta = v * std::f32::consts::PI;
        let (sin_t, cos_t) = (theta.sin(), theta.cos());
        for ix in 0..=slices {
            let u = ix as f32 / slices as f32;
            let phi = if ix == slices {
                0.0
            } else {
                u * std::f32::consts::TAU
            };
            let dir = Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin()).normalize();
            let p = dir * rock_radius(dir);
            positions.push(p.to_array());
            normals.push(dir.to_array());
            uvs.push([u, v]);
        }
    }
    let stride = slices + 1;
    for iy in 0..stacks {
        for ix in 0..slices {
            let a = (iy * stride + ix) as u32;
            let b = (iy * stride + ix + 1) as u32;
            let c = ((iy + 1) * stride + ix) as u32;
            let d = ((iy + 1) * stride + ix + 1) as u32;
            if iy != 0 {
                indices.extend_from_slice(&[a, b, c]);
            }
            if iy != stacks - 1 {
                indices.extend_from_slice(&[b, d, c]);
            }
        }
    }
    (positions, normals, uvs, indices)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let stacks: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(100);
    let slices: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(103);
    let (pos, nrm, uv, idx) = rock(stacks, slices, 5.0);
    println!("tris={} verts={}", idx.len() / 3, pos.len());
    let t0 = Instant::now();
    let mesh = ClusterDagBuilder::build(&pos, &nrm, &uv, &idx);
    println!(
        "builder_ms={:.1} total_clusters={} lod_counts={:?} lod_tris={:?}",
        t0.elapsed().as_secs_f64() * 1000.0,
        mesh.total_clusters(),
        mesh.lod_cluster_counts,
        mesh.lod_triangle_counts
    );
}
