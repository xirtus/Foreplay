//! Temporary numeric probe: dump the decoded MC Tina head surface in the
//! Persona coordinate frame used by persona_mc_tina_clay, for comparison with
//! the raw UE hair root positions and binding target triangles.
//!
//!   cargo run --locked -p foreplay-render --example persona_hair_seat_probe -- \
//!     port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna /tmp/hair_seat_probe

use std::{env, fs, path::Path};

use foreplay_persona::dna_v28::DnaV28Document;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let dna = args
        .first()
        .map(String::as_str)
        .unwrap_or("port_mounts/persona-mc-tina-dna/SKM_Face_DNA.dna");
    let out = Path::new(
        args.get(1)
            .map(String::as_str)
            .unwrap_or("/tmp/hair_seat_probe"),
    );
    fs::create_dir_all(out)?;
    let bytes = fs::read(dna)?;
    let doc = DnaV28Document::parse(&bytes)?;
    let geo = doc.geometry.as_ref().ok_or("no geometry")?;
    let lod0: Vec<usize> = doc
        .definition
        .mesh_indices_for_lod(0)
        .ok_or("no LOD0")?
        .iter()
        .map(|&i| usize::from(i))
        .collect();
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut tri: Vec<u32> = Vec::new();
    let mut head_count = 0usize;
    for mi in lod0 {
        let name = doc
            .definition
            .mesh_names
            .get(mi)
            .map_or("?", String::as_str);
        if !name.starts_with("head") {
            continue;
        }
        head_count += 1;
        let mesh = &geo.meshes[mi];
        let base = pos.len() as u32;
        for p in &mesh.positions {
            pos.push([-p[0] * 0.01, p[1] * 0.01 + 0.131, p[2] * 0.01 + 0.024]);
        }
        for face in &mesh.faces {
            let idx: Vec<u32> = face
                .layout_indices
                .iter()
                .map(|&li| base + mesh.vertex_layouts[li as usize].position_index)
                .collect();
            if idx.len() < 3 {
                continue;
            }
            for k in 1..idx.len() - 1 {
                tri.extend_from_slice(&[idx[0], idx[k], idx[k + 1]]);
            }
        }
        let mut mn = [f32::INFINITY; 3];
        let mut mx = [f32::NEG_INFINITY; 3];
        for p in &mesh.positions {
            let q = [-p[0] * 0.01, p[1] * 0.01 + 0.131, p[2] * 0.01 + 0.024];
            for c in 0..3 {
                mn[c] = mn[c].min(q[c]);
                mx[c] = mx[c].max(q[c]);
            }
        }
        println!(
            "head mesh {mi} {name}: positions={} layouts={} faces={} bbox=({:?},{:?})",
            mesh.positions.len(),
            mesh.vertex_layouts.len(),
            mesh.faces.len(),
            mn,
            mx
        );
    }
    println!(
        "head meshes={head_count} total_positions={} total_triangles={}",
        pos.len(),
        tri.len() / 3
    );
    let mut pb = Vec::with_capacity(pos.len() * 12);
    for p in &pos {
        for c in p {
            pb.extend_from_slice(&c.to_le_bytes());
        }
    }
    let mut ib = Vec::with_capacity(tri.len() * 4);
    for i in &tri {
        ib.extend_from_slice(&i.to_le_bytes());
    }
    fs::write(out.join("head_positions_f32.bin"), &pb)?;
    fs::write(out.join("head_triangles_u32.bin"), &ib)?;
    println!("wrote {}", out.join("head_positions_f32.bin").display());
    println!("wrote {}", out.join("head_triangles_u32.bin").display());
    Ok(())
}
