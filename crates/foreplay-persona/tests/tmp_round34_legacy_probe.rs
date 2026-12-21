use std::path::Path;
use foreplay_persona::dna_codec::DnaReader;
use foreplay_persona::rig_eval::PersonaRigSolver;

#[test]
fn probe_legacy_reader_on_author25() {
    for name in ["body.dna", "head.dna"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../port_mounts/persona-mc-tina-author-dna").join(name);
        let bytes = std::fs::read(&path).unwrap();
        let mut r = DnaReader::new(&bytes);
        match r.parse_full_layers() {
            Ok((parsed, def, behv, geom)) => {
                println!("{name}: legacy ok joints={} meshes={} psd_entries={} joint_drives={} bs_count={} version={}.{} geom_meshes={}",
                    def.joint_names.len(), def.mesh_names.len(), behv.psd_entries.len(), behv.joint_drives.len(), behv.blendshape_count,
                    parsed.version_major, parsed.version_minor, geom.mesh_vertex_counts.len());
                let solver = PersonaRigSolver::from_dna_layers(&def, &behv);
                println!("  solver joint_count={} psd_entries={} bs={}", solver.joint_count(), solver.psd_entries.len(), solver.blendshape_count);
            }
            Err(e) => println!("{name}: legacy ERROR {e:?}"),
        }
    }
}
