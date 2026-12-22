#[test]
fn wet_look_wgsl_validates() {
    let src = format!(
        "{}\n@fragment fn fs() -> @location(0) vec4<f32> {{
            let n = vec3<f32>(0.0, 1.0, 0.0);
            let v = normalize(vec3<f32>(0.0, 1.0, 1.0));
            let c = wet_albedo(vec3<f32>(0.5), 0.5, 26.0, 0.68);
            let s = wet_sheen(n, n, v, n, 0.5, 0.0, 26.0, 1.0, vec3<f32>(1.0), vec3<f32>(0.5));
            let f = wet_film(n, v, 0.001);
            return vec4<f32>(c + s + vec3<f32>(f), 1.0);
        }}",
        foreplay_wetness::WET_LOOK_WGSL
    );
    let module = naga::front::wgsl::parse_str(&src).expect("parse");
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .expect("validate");
}
