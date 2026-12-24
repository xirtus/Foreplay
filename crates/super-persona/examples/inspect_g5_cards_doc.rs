//! Round-62: open a CharacterDocument and print its persisted groom cards
//! receipt + render config (reopen evidence).
use std::env;
use super_persona::CharacterDocument;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args().nth(1).ok_or("usage: inspect_g5_cards_doc <doc.persona.json>")?;
    let doc = CharacterDocument::open(std::path::Path::new(&path))?;
    let r = doc.authored_groom().ok_or("no authored groom receipt")?;
    let c = r.cards().ok_or("no persisted cards")?;
    let rc = r.render_config();
    println!("opus: {}", path);
    println!("cards quad_count={} atlas={}x{} geometry_sha256={} atlas_sha256={:?} atlas={}x{} provenance={}",
        c.quad_count, c.atlas_cols, c.atlas_rows, c.geometry_sha256, c.atlas_sha256, c.atlas_width, c.atlas_height, c.provenance);
    println!("render_config subdivisions={} cards_enabled={} physics_enabled={} damping={} collision_radius_m={} gravity_scale={}",
        rc.strand_lod_subdivisions, rc.cards_enabled, rc.physics_enabled, rc.physics_damping, rc.physics_collision_radius_m, rc.physics_gravity_scale);
    if let Some(ph) = &c.physics_state { println!("physics_state solver={} steps={} strands={} particles={} state_sha256={} initial={} finite={} changed={}", ph.solver, ph.steps, ph.strand_count, ph.particle_count, ph.state_sha256, ph.initial_state_sha256, ph.finite, ph.state_changed); } else { println!("physics_state: none"); }
    // save/reopen round-trip through JSON
    let json = serde_json::to_string(&doc)?;
    let again: CharacterDocument = serde_json::from_str(&json)?;
    assert_eq!(again, doc);
    println!("serde round-trip: equal (reopen preserved cards + render_config)");
    Ok(())
}
