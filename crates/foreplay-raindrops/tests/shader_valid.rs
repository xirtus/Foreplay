//! The showcase shader must parse and validate without a GPU.

#[test]
fn raindrops_wgsl_validates() {
    let src = foreplay_raindrops::gpu::SHADER_SRC;
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default());
    v.validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    for ep in ["cs_height", "cs_trace", "vs_full", "fs_post"] {
        assert!(module.entry_points.iter().any(|e| e.name == ep), "missing entry point {ep}");
    }
}

#[test]
fn rain_world_wgsl_validates() {
    let owned = foreplay_raindrops::world::shader_source();
    let src = owned.as_str();
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default());
    v.validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    for ep in ["vs_full", "fs_rain"] {
        assert!(module.entry_points.iter().any(|e| e.name == ep), "missing entry point {ep}");
    }
}

#[test]
fn lens_wgsl_validates() {
    let src = foreplay_raindrops::lens::LENS_WGSL;
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::default());
    v.validate(&module).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
}
