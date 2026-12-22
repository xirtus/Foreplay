//! Round-70 G5-2: run the existing GPU hair FTL-XPBD compute step
//! (`PersonaHairGpuPipeline::dispatch_ftl_xpbd_step`) on 16 real Studio guide
//! strands and persist the resulting particle state (hash + counts).
use std::{fs, path::Path};
use foreplay_persona::{HairCurveXpbdAttrs, HairStrand, HairVolumeVoxelGrid};
use foreplay_render::{HairParticleGpu, HairXpbdSimUniformsGpu, PersonaHairGpuPipeline, WgpuRenderDevice};
use sha2::{Digest, Sha256};

fn hash_particles(upload: &foreplay_render::HairXpbdGpuUpload) -> String {
    let mut h = Sha256::new();
    for p in &upload.particles {
        for v in p.pos_inv_mass { h.update(v.to_le_bytes()); }
        for v in p.prev_pos_rest_len { h.update(v.to_le_bytes()); }
        for v in p.rest_dir_u { h.update(v.to_le_bytes()); }
    }
    format!("{:x}", h.finalize())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = root.join("port_mounts/persona-tina-g5-2-cards");
    let rec: serde_json::Value = serde_json::from_slice(&fs::read(out.join("studio-seat/studio-seat-cards-receipt.json"))?)?;
    let gids: Vec<usize> = rec["guide_source_ids"].as_array().ok_or("no guide ids")?.iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let all: Vec<HairStrand> = serde_json::from_slice(&fs::read(out.join("studio-authored-strands.json"))?)?;
    let n = 16usize;
    let strands: Vec<HairStrand> = gids.iter().take(n).map(|&i| all[i].clone()).collect();
    let attrs: Vec<HairCurveXpbdAttrs> = (0..n).map(|i| HairCurveXpbdAttrs::ponytail(i as u16 + 1, 0.4, 0.8)).collect();

    let rd = WgpuRenderDevice::new_or_fallback();
    let (Some(device), Some(queue)) = (rd.device(), rd.queue()) else { return Err("no GPU device".into()); };
    let pipeline = PersonaHairGpuPipeline::new(device, wgpu::TextureFormat::Rgba16Float).map_err(|e| e.to_string())?;
    let grid = HairVolumeVoxelGrid::from_strands(&strands, [8, 8, 8], 0.08, 0.02, 8.0);
    let mut upload = PersonaHairGpuPipeline::pack_xpbd_upload(&strands, &attrs, &grid);
    let initial_sha = hash_particles(&upload);
    let mut uniforms = HairXpbdSimUniformsGpu::default();
    uniforms.voxel_bounds_min_pressure = [grid.bounds_min.x, grid.bounds_min.y, grid.bounds_min.z, 1.0];
    uniforms.voxel_bounds_max_hold = [grid.bounds_max.x, grid.bounds_max.y, grid.bounds_max.z, 0.85];
    uniforms.voxel_dims_and_counts = [grid.dims[0], grid.dims[1], grid.dims[2], strands.len() as u32];
    for step in 1..=2u32 {
        pipeline.dispatch_ftl_xpbd_step(device, queue, &uniforms, &mut upload).map_err(|e| e.to_string())?;
        println!("xpbd step {step}: particles {} sha {}", upload.particles.len(), &hash_particles(&upload)[..16]);
    }
    let finite = upload.particles.iter().all(|p| p.pos_inv_mass.iter().all(|v| v.is_finite()));
    let state_sha = hash_particles(&upload);
    // Round-73: persist the full particle state (12 f32 = 48 B per HairParticleGpu)
    // next to the document and bind it by sha.
    let docdir = Path::new("/Users/xmacbookm5/Projects/persona/metahuman/MC Tina - Persona Wardrobe Fit Study");
    let state_file = "Tina.g5-cards.xpbd-state.bin";
    let mut bytes = Vec::with_capacity(upload.particles.len() * 48);
    for p in &upload.particles {
        for v in p.pos_inv_mass { bytes.extend_from_slice(&v.to_le_bytes()); }
        for v in p.prev_pos_rest_len { bytes.extend_from_slice(&v.to_le_bytes()); }
        for v in p.rest_dir_u { bytes.extend_from_slice(&v.to_le_bytes()); }
    }
    fs::write(docdir.join(state_file), &bytes)?;
    println!("wrote {state_file} {} bytes", bytes.len());
    let state = serde_json::json!({
        "state_file": state_file,
        "solver": "persona_hair_ftl_xpbd_gpu",
        "steps": 2,
        "dt_seconds": uniforms.dt_substep_gravity_damping[0],
        "substeps": uniforms.dt_substep_gravity_damping[1],
        "gravity_y": uniforms.dt_substep_gravity_damping[2],
        "damping": uniforms.dt_substep_gravity_damping[3],
        "strand_count": strands.len(),
        "particle_count": upload.particles.len(),
        "finite": finite,
        "initial_state_sha256": initial_sha,
        "state_sha256": state_sha,
        "state_changed": state_sha != initial_sha,
        "note": "real GPU FTL-XPBD output after 2 steps on 16 Studio guide strands; persisted state hash"
    });
    fs::write(out.join("g5_card_xpbd_state.json"), serde_json::to_vec_pretty(&state)?)?;
    println!("{}", serde_json::to_string(&state)?);

    if std::env::var("G5_XPBD_REOPEN").is_ok() {
        // Reopen: read the persisted document physics_state, verify the state
        // file sha, rebuild a fresh upload, re-inject positions, run one real step.
        let doc: serde_json::Value = serde_json::from_slice(&fs::read(docdir.join("Tina.g5-cards.persona.json"))?)?;
        let ph = &doc["authored_groom"]["cards"]["physics_state"];
        let want = ph["state_sha256"].as_str().ok_or("no state sha")?;
        let fname = ph["state_file"].as_str().ok_or("no state_file")?;
        let bytes = fs::read(docdir.join(fname))?;
        let got = format!("{:x}", Sha256::digest(&bytes));
        assert_eq!(got, want, "persisted state file sha must match receipt");
        assert_eq!(bytes.len(), upload.particles.len() * 48);
        let mut fresh = PersonaHairGpuPipeline::pack_xpbd_upload(&strands, &attrs, &grid);
        let mut vals = Vec::with_capacity(bytes.len() / 4);
        for c in bytes.chunks_exact(4) { vals.push(f32::from_le_bytes(c.try_into().unwrap())); }
        fresh.particles.clear();
        for c in vals.chunks_exact(12) {
            let mut pm = [0.0f32; 4]; let mut pr = [0.0f32; 4]; let mut rd = [0.0f32; 4];
            pm.copy_from_slice(&c[0..4]); pr.copy_from_slice(&c[4..8]); rd.copy_from_slice(&c[8..12]);
            fresh.particles.push(HairParticleGpu { pos_inv_mass: pm, prev_pos_rest_len: pr, rest_dir_u: rd });
        }
        let before = hash_particles(&fresh);
        assert_eq!(before, want.to_string(), "re-injected state must hash to the receipt state");
        pipeline.dispatch_ftl_xpbd_step(device, queue, &uniforms, &mut fresh).map_err(|e| e.to_string())?;
        let after = hash_particles(&fresh);
        let reopen_info = serde_json::json!({
            "reopened_from_document": true, "state_sha256": want, "state_sha256_verified": true,
            "reopened_state_before_step_sha256": before, "after_reinjected_step_sha256": after,
            "changed_after_reinjection": after != before.to_string(), "state_file": fname,
        });
        fs::write(out.join("g5_card_xpbd_reopen.json"), serde_json::to_vec_pretty(&reopen_info)?)?;
        println!("REOPEN {}", serde_json::to_string(&reopen_info)?);
    }
    Ok(())
}
