//! Round-64: cards baked from the STUDIO authored-groom seat strands (the
//! same 68,005 HairStrand vec the Studio hero pass renders), stride sampled
//! guide clusters (~715), follower spread derived narrow widths.

use std::{fs, path::Path};
use bevy_math::Vec3;
use foreplay_persona::{HairCardTextureAtlas, HairLockCluster, HairStrand, StrandToCardBaker};
use sha2::{Digest, Sha256};

const OUT: &str = "port_mounts/persona-tina-g5-2-cards/studio-seat";

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let pm = root.join("port_mounts");
    let strands: Vec<HairStrand> = serde_json::from_slice(
        &fs::read(pm.join("persona-tina-g5-2-cards/studio-authored-strands.json"))?,
    )?;
    let guide_step: usize = std::env::var("G5_STUDIO_GUIDE_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
    let guide_indices: Vec<usize> = if std::env::var("G5_STUDIO_GUIDE_MODE").ok().as_deref() == Some("real") {
        // Round 65: pgdraw source_id is 0..68004 identity (parsed from Curves.pgdraw), so
        // the C++ strand-meta guide flags map directly to the Studio strand order.
        let meta = fs::read(pm.join("persona-mc-tina-groom-cpp-strand-meta.bin"))?;
        let start = 213862usize;
        (0..68005usize).filter(|i| {
            let off = (start + i) * 12 + 4;
            i32::from_le_bytes(meta[off..off+4].try_into().unwrap()) == 1
        }).collect()
    } else if std::env::var("G5_STUDIO_GUIDE_MODE").ok().as_deref() == Some("long") {
        let want: usize = std::env::var("G5_STUDIO_GUIDE_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(715);
        let mut lens: Vec<(f32, usize)> = strands.iter().enumerate().map(|(i, s)| {
            let mut prev = s.root_pos; let mut length = 0.0f32;
            for p in &s.control_points { length += (p - prev).length(); prev = *p; }
            (length, i)
        }).collect();
        lens.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut v: Vec<usize> = lens.iter().take(want).map(|(_, i)| *i).collect();
        v.sort();
        v
    } else {
        (0..strands.len()).step_by(guide_step).collect()
    };
    let local: usize = strands.iter().map(|s| s.control_points.len() + 1).sum();
    println!("studio seat strands: {} · {} vertices · {} stride guides", strands.len(), local, guide_indices.len());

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
    if std::env::var("G5_STUDIO_NO_NARROW").is_ok() { for f in &mut factors { *f = 1.0; } }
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
    fs::write(root.join(OUT).join("studio-seat-cards.geometry.json"), &geometry)?;
    fs::write(root.join(OUT).join("studio-seat-cards.atlas.rgba"), &atlas_tex.rgba_data)?;
    let receipt = serde_json::json!({
        "quad_count": quad_count,
        "atlas_cols": atlas.atlas_cols,
        "atlas_rows": atlas.atlas_rows,
        "geometry_sha256": geometry_sha,
        "atlas_sha256": atlas_sha,
        "atlas_width": atlas_tex.width,
        "atlas_height": atlas_tex.height,
        "provenance": "strand_to_card_baker_derived",
        "source_groom": "studio_authored_groom_MessyWavy",
        "source_strands": strands.len(),
        "source_guides_used": guide_indices.len(),
        "source_vertices": local,
        "baker": "foreplay_persona::StrandToCardBaker::bake_cards(strands, stride_guide_clusters, 4, 4)",
        "note": "derived cards from full source strands; NOT source card geometry",
        "guide_source_ids": guide_indices.iter().map(|&i| i as u32).collect::<Vec<u32>>(),
        "guide_source_id_basis": "pgdraw_source_id_identity_cpp_guide_flag",
        "width_rule": "per-lock full width = clamp(0.25 * mean follower-root spread, 0.2mm, 2mm); quads narrowed about centreline"
    });
    fs::write(root.join(OUT).join("studio-seat-cards-receipt.json"), serde_json::to_vec_pretty(&receipt)?)?;
    println!("wrote {OUT}/studio-seat-cards-receipt.json geometry_sha={geometry_sha} atlas_sha={atlas_sha}");
    Ok(())
}
