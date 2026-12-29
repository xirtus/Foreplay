//! Every Flora shader parses and validates.
fn check(name: &str, src: &str) -> naga::Module {
    let common = format!("{}\n{}", foreplay_ground::WIND_WGSL, include_str!("../src/shaders/common.wgsl"));
    validate(name, &format!("{common}\n{src}"))
}

fn validate(name: &str, full: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(full)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(full)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(full)));
    module
}

#[test]
fn shaders_validate() {
    let cull = check("cull", include_str!("../src/shaders/cull.wgsl"));
    let draw = check(
        "draw",
        concat!(
            include_str!("../src/shaders/draw.wgsl"),
            "\n",
            include_str!("../src/shaders/light.wgsl")
        ),
    );
    let post = check("post", include_str!("../src/shaders/post.wgsl"));
    let _splat = check("splat", include_str!("../src/shaders/splat.wgsl"));
    let _strip = validate("impostor_strip_bake", include_str!("../src/shaders/impostor_strip_bake.wgsl"));

    let has_ep = |m: &naga::Module, name: &str| m.entry_points.iter().any(|ep| ep.name == name);
    for ep in ["cull", "finalize"] {
        assert!(has_ep(&cull, ep), "cull missing entry point {ep}");
    }
    for ep in [
        "vs_leaf",
        "fs_leaf",
        "fs_leaf_shadow",
        "fs_leaf_bake",
        "vs_leaf_opaque",
        "fs_leaf_opaque",
        "fs_leaf_opaque_fade",
        "vs_bark",
        "fs_bark",
        "fs_bark_opaque",
        "fs_bark_bake",
        "vs_imp",
        "fs_imp",
        "fs_imp_far",
        "fs_imp_shadow",
        "vs_terrain",
        "vs_terrain_shadow",
        "vs_terrain_detail",
        "fs_terrain",
        "fs_terrain_coarse",
        "vs_sky",
        "fs_sky",
        "vs_particle",
        "fs_particle",
    ] {
        assert!(has_ep(&draw, ep), "draw missing entry point {ep}");
    }
    assert!(
        !has_ep(&draw, "vs_terrain_detail_shadow"),
        "dead entry point vs_terrain_detail_shadow must stay removed"
    );
    for ep in ["vs_post", "fs_shafts", "fs_shafts_blur_h", "fs_post"] {
        assert!(has_ep(&post, ep), "post missing entry point {ep}");
    }
}

#[test]
fn perf_hoisting_and_dead_code_invariants() {
    let draw_src = include_str!("../src/shaders/draw.wgsl");
    let common_src = include_str!("../src/shaders/common.wgsl");
    assert!(
        !draw_src.contains("eval_causal_flora_response"),
        "draw.wgsl must read precomputed frame.causal_a/causal_b instead of eval_causal_flora_response"
    );
    for hoisted in ["tree_wind(", "tree_gust(", "koopman_wind_offset(", "guard_foliage_jitter("] {
        assert!(
            !draw_src.contains(hoisted),
            "draw.wgsl must read compute-hoisted vis_wind instead of calling {hoisted}"
        );
    }
    assert!(
        !common_src.contains("omm64_quad_skip"),
        "dead omm64_quad_skip should stay removed from common.wgsl"
    );
    assert!(
        common_src.contains("fn omm64_alpha_skip"),
        "omm64_alpha_skip must remain for splat.wgsl"
    );
}

#[test]
fn the_floor_validates_inside_tesseras_shader() {
    validate("floor", &foreplay_tessera_scatter::gbuffer_shader(&foreplay_flora::floor::material_wgsl()));
}
