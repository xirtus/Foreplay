//! Round-62 G5-2: deterministic derived hair cards from the full MC Tina
//! MessyWavy source strands (68,005) via the existing StrandToCardBaker.
//! Writes the card geometry JSON + receipt + texture atlas hash (provenance
//! `strand_to_card_baker_derived`, NOT source card data).

use std::{fs, path::Path};
use bevy_math::Vec3;
use foreplay_persona::{HairCardTextureAtlas, HairLockCluster, HairStrand, StrandToCardBaker};
use sha2::{Digest, Sha256};

const SEAT: [f32; 3] = [-0.0175, -0.1416, 0.0031];
const OUT: &str = "port_mounts/persona-tina-g5-2-cards";

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pm = root.join("port_mounts");
    let manifest: serde_json::Value =
        serde_json::from_slice(&fs::read(pm.join("persona-mc-tina-groom-cpp-strand-manifest.json"))?)?;
    let groom = manifest["grooms"]
        .as_array()
        .ok_or("no grooms")?
        .iter()
        .find(|g| g["groom"].as_str().is_some_and(|n| n.contains("MessyWavy")))
        .ok_or("MessyWavy missing")?;
    let strand_start = groom["strand_start_index"].as_u64().ok_or("start")? as usize;
    let strand_count = groom["strand_count"].as_u64().ok_or("count")? as usize;
    let vertex_start = groom["vertex_start_index"].as_u64().ok_or("vstart")? as usize;
    let vertex_count = groom["vertex_count"].as_u64().ok_or("vcount")? as usize;
    let guide_expected = groom["guide_strands"].as_u64().ok_or("guides")? as usize;
    assert_eq!(strand_count, 68_005);
    assert_eq!(vertex_count, 3_115_191);

    let meta = fs::read(pm.join("persona-mc-tina-groom-cpp-strand-meta.bin"))?;
    let verts = fs::read(pm.join("persona-mc-tina-groom-cpp-strand-vertices.bin"))?;
    let widths_raw = fs::read(pm.join("persona-mc-tina-groom-attrs-messy-vertex-width-f32.bin"))?;
    let colors_raw = fs::read(pm.join("persona-mc-tina-groom-attrs-messy-vertex-color-f32.bin"))?;
    let widths: Vec<f32> = widths_raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let colors: Vec<f32> = colors_raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(widths.len(), vertex_count);
    assert_eq!(colors.len(), vertex_count * 3);

    let mut strands: Vec<HairStrand> = Vec::with_capacity(strand_count);
    let mut guide_indices: Vec<usize> = Vec::new();
    let mut local = 0usize;
    for rec in strand_start..strand_start + strand_count {
        let vc = i32::from_le_bytes(meta[rec * 12..rec * 12 + 4].try_into()?) as usize;
        let guide = i32::from_le_bytes(meta[rec * 12 + 4..rec * 12 + 8].try_into()?) == 1;
        let mut pts = Vec::with_capacity(vc);
        for k in 0..vc {
            let po = (vertex_start + local + k) * 12;
            let ux = f32::from_le_bytes(verts[po..po + 4].try_into()?);
            let uy = f32::from_le_bytes(verts[po + 4..po + 8].try_into()?);
            let uz = f32::from_le_bytes(verts[po + 8..po + 12].try_into()?);
            pts.push(Vec3::new(uy * 0.01, uz * 0.01 + 0.131 + SEAT[1], ux * 0.01 + 0.024 + SEAT[2]));
        }
        let w = widths[local..local + vc]
            .iter()
            .map(|&w| if guide && w == 0.0 { 0.01 } else { w } * 0.005)
            .collect();
        let mut r = 0.0f64; let mut g = 0.0f64; let mut b = 0.0f64;
        for c in colors[local * 3..(local + vc) * 3].chunks_exact(3) { r += c[0] as f64; g += c[1] as f64; b += c[2] as f64; }
        let inv = 1.0 / vc as f64;
        let tint = Vec3::new((r * inv) as f32, (g * inv) as f32, (b * inv) as f32);
        let normal = (pts[1] - pts[0]).normalize_or(Vec3::Y);
        if guide { guide_indices.push(strands.len()); }
        strands.push(HairStrand { root_pos: pts[0], root_normal: normal, control_points: pts[1..].to_vec(), widths: w, tint });
        local += vc;
    }
    assert_eq!(local, vertex_count);
    assert_eq!(guide_indices.len(), guide_expected);
    println!("loaded {} strands / {} vertices / {} guides", strands.len(), local, guide_indices.len());

    // Assign every non-guide follower to its nearest guide root (Euclidean).
    let mut guide_of = vec![usize::MAX; strands.len()];
    for &g in &guide_indices { guide_of[g] = guide_indices.binary_search(&g).unwrap_or(0); }
    let guide_roots: Vec<Vec3> = guide_indices.iter().map(|&g| strands[g].root_pos).collect();
    let mut follower_counts = vec![0usize; guide_indices.len()];
    let mut spread_sum = vec![0f64; guide_indices.len()];
    for (si, s) in strands.iter().enumerate() {
        if guide_of[si] != usize::MAX { continue; }
        let mut best = 0usize; let mut bd = f32::MAX;
        for (gi, gr) in guide_roots.iter().enumerate() {
            let d = (s.root_pos - *gr).length_squared();
            if d < bd { bd = d; best = gi; }
        }
        guide_of[si] = best;
        follower_counts[best] += 1;
        spread_sum[best] += (bd.sqrt()) as f64;
    }
    let spreads: Vec<f32> = (0..guide_indices.len()).map(|gi| if follower_counts[gi] > 0 { (spread_sum[gi] / follower_counts[gi] as f64) as f32 } else { 0.0 }).collect();
    let mut sorted = spreads.clone(); sorted.sort_by(|a,b| a.partial_cmp(b).unwrap());
    let q = |f: f32| sorted[((sorted.len() as f32 - 1.0) * f).round() as usize];
    let followers_assigned: usize = follower_counts.iter().sum();
    println!("follower assignment: {followers_assigned} followers → {} guides; spread m: min {:.4} p25 {:.4} p50 {:.4} p75 {:.4} p95 {:.4} max {:.4}",
        guide_indices.len(), sorted[0], q(0.25), q(0.5), q(0.75), q(0.95), *sorted.last().unwrap());

    let clusters: Vec<HairLockCluster> = guide_indices
        .iter()
        .enumerate()
        .map(|(i, &g)| HairLockCluster {
            id: i as u32, guide_index: g,
            strand_indices: guide_of.iter().enumerate().filter(|(_, gi)| **gi == i).map(|(si, _)| si).collect(),
            clump_factor: 0.0, curl_amplitude: 0.0,
        })
        .collect();
    let mut atlas = StrandToCardBaker::bake_cards(&strands, &clusters, 4, 4);
    // Round-63: the baker clamps cards to >= 2 mm wide. Derive a per-lock
    // narrow width from the follower spread and shrink the baked quads about
    // their centreline. target full width = 0.25 * mean follower-root spread
    // (clamped 0.2..2 mm). Very small spreads stay at the 0.2 mm floor.
    let mut factors = vec![1.0f32; guide_indices.len()];
    for gi in 0..guide_indices.len() {
        let target_w = (spreads[gi] * 0.25).clamp(0.0002, 0.002);
        factors[gi] = (target_w / 0.002).clamp(0.05, 1.0);
    }
    for q in &mut atlas.quads {
        let f = factors[q.lock_id as usize];
        let c0 = (q.positions[0] + q.positions[1]) * 0.5;
        let c1 = (q.positions[2] + q.positions[3]) * 0.5;
        q.positions[0] = c0 + (q.positions[0] - c0) * f;
        q.positions[1] = c0 + (q.positions[1] - c0) * f;
        q.positions[2] = c1 + (q.positions[2] - c1) * f;
        q.positions[3] = c1 + (q.positions[3] - c1) * f;
    }
    let mut fs = factors.clone(); fs.sort_by(|a,b| a.partial_cmp(b).unwrap());
    println!("narrow width factors: min {:.3} p50 {:.3} max {:.3} (target = 0.25*spread, 0.2..2 mm)", fs[0], fs[fs.len()/2], fs[fs.len()-1]);
    let quad_count = atlas.quads.len();
    assert!(quad_count > 0);
    let mut finite = true;
    for q in &atlas.quads { for p in q.positions { finite &= p.is_finite(); } finite &= q.tangent.is_finite(); }
    println!("baked cards: {quad_count} quads, atlas {}x{}, finite={finite}", atlas.atlas_cols, atlas.atlas_rows);

    let geometry = serde_json::to_vec(&atlas)?;
    let geometry_sha = sha256_hex(&geometry);
    let atlas_tex = HairCardTextureAtlas::bake_procedural_strand_atlas(1024, 1024, 4, 4);
    let atlas_sha = sha256_hex(&atlas_tex.rgba_data);

    fs::create_dir_all(root.join(OUT))?;
    fs::write(root.join(OUT).join("messy-cards.geometry.json"), &geometry)?;
    fs::write(root.join(OUT).join("messy-cards.atlas.rgba"), &atlas_tex.rgba_data)?;
    let receipt = serde_json::json!({
        "quad_count": quad_count,
        "atlas_cols": atlas.atlas_cols,
        "atlas_rows": atlas.atlas_rows,
        "geometry_sha256": geometry_sha,
        "atlas_sha256": atlas_sha,
        "atlas_width": atlas_tex.width,
        "atlas_height": atlas_tex.height,
        "provenance": "strand_to_card_baker_derived",
        "source_groom": "G_Hair_F_Ponytail_MessyWavy_01",
        "source_strands": strands.len(),
        "source_guides_used": guide_indices.len(),
        "source_vertices": local,
        "baker": "foreplay_persona::StrandToCardBaker::bake_cards(strands, guide_clusters, 4, 4)",
        "note": "derived cards from full source strands; NOT source card geometry",
        "guide_source_ids": guide_indices.iter().map(|&i| i as u32).collect::<Vec<u32>>(),
        "guide_source_id_basis": "pgdraw_source_id_identity_cpp_guide_flag",
        "width_rule": "per-lock full width = clamp(0.25 * mean follower-root spread, 0.2mm, 2mm); quads narrowed about centreline"
    });
    fs::write(root.join(OUT).join("g5_cards_receipt.json"), serde_json::to_vec_pretty(&receipt)?)?;
    println!("wrote {OUT}/g5_cards_receipt.json geometry_sha={geometry_sha} atlas_sha={atlas_sha}");
    Ok(())
}
