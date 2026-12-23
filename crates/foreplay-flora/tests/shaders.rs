//! Every Flora shader parses and validates.
fn check(name: &str, src: &str) {
    let common = format!("{}\n{}", foreplay_ground::WIND_WGSL, include_str!("../src/shaders/common.wgsl"));
    validate(name, &format!("{common}\n{src}"));
}

fn validate(name: &str, full: &str) {
    let module = naga::front::wgsl::parse_str(full)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(full)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(full)));
}

#[test]
fn shaders_validate() {
    check("cull", include_str!("../src/shaders/cull.wgsl"));
    check("draw", concat!(include_str!("../src/shaders/draw.wgsl"), "\n", include_str!("../src/shaders/light.wgsl")));
    check("post", include_str!("../src/shaders/post.wgsl"));
    check("splat", include_str!("../src/shaders/splat.wgsl"));
}

#[test]
fn the_floor_validates_inside_tesseras_shader() {
    validate("floor", &foreplay_tessera_scatter::gbuffer_shader(&foreplay_flora::floor::material_wgsl()));
}
