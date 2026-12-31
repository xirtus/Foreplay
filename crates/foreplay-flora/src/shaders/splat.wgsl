// SPDX-License-Identifier: MPL-2.0
// Flora RelightableFloraSplat48, LightFieldKan2KiB, FarCanopyAggregate64 & SoftwareOmm64 Ray/Splat Compute.

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> flora_dyn: FloraDynamicState;
@group(0) @binding(2) var<storage, read> splats: array<RelightableFloraSplat48>;
@group(0) @binding(3) var<storage, read> kan_tables: array<LightFieldKan2KiB>;
@group(0) @binding(4) var<storage, read> far_aggregates: array<FarCanopyAggregate64>;
@group(0) @binding(5) var<storage, read> leaf_omms: array<LeafQuadOmm>;
@group(0) @binding(6) var<storage, read_write> out_radiance: array<vec4<f32>>;

struct SplatRayQuery {
    origin_dist: vec4<f32>, // xyz = ray origin, w = t_max
    dir_species: vec4<f32>, // xyz = ray dir, w = bitcast species_id
    bary_uv: vec4<f32>,     // xyz = bary, w = unused
};

@group(0) @binding(7) var<storage, read> ray_queries: array<SplatRayQuery>;

@compute @workgroup_size(64, 1, 1)
fn cs_eval_flora_splats_and_kan(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= arrayLength(&splats)) {
        return;
    }
    let s = splats[idx];
    let pos = vec3<f32>(s.px, s.py, s.pz);
    let dist_m = distance(pos, frame.cam_pos.xyz);
    let px = vec2<u32>(idx & 1023u, idx >> 10u);

    // 4-tier blue-noise stochastic transition: 140..200m splats -> 200+ m KAN + hierarchical far aggregates
    let use_far_kan = blue_noise_lod_transition(px, dist_m, 200.0, 260.0);
    let view_dir = normalize(frame.cam_pos.xyz - pos);
    let n_kan = arrayLength(&kan_tables);

    let cr = eval_causal_flora_response(
        frame.causal.x,
        frame.causal.y,
        frame.causal.z,
        frame.causal.w,
        frame.weather.y,
        frame.season.w,
        false,
    );

    if (use_far_kan && n_kan > 0u) {
        let species_id = min(s.flags_lod & 0xFFu, n_kan - 1u);
        let kan = eval_light_field_kan_2kib(
            kan_tables[species_id],
            view_dir,
            frame.sun_dir.xyz,
            vec2<f32>(0.5, 0.5),
            frame.season.x,
        );
        var col = kan.rgb * cr.porosity_darken;
        col = mix(col, vec3<f32>(0.02), cr.char_blackening) + cr.emissive_rgb;
        // Blend with hierarchical far-canopy aggregate if present
        if (arrayLength(&far_aggregates) > 0u) {
            let agg = far_aggregates[idx % arrayLength(&far_aggregates)];
            let agg_alb = unpack_r11g11b10f(agg.albedo_r11g11b10f);
            let agg_den = unpack2x16float(agg.density_opacity_fp16);
            col = mix(col, agg_alb * frame.sun_col.rgb * frame.sun_dir.w + col * 0.5, clamp(agg_den.x * 0.25, 0.0, 0.4));
        }
        out_radiance[idx] = vec4<f32>(col, kan.a * cr.leaf_retention);
        return;
    }

    // Apply jitter-guarded Koopman wind offset and relight the 48 B splat dynamically
    let wind_disp = guard_foliage_jitter(flora_dyn, 0.65, 6.0, 0.7, f32(idx & 255u) / 255.0, 8.0);
    let dyn_view = normalize(frame.cam_pos.xyz - (pos + wind_disp));
    var lit = relight_flora_splat(
        s,
        dyn_view,
        frame.sun_dir.xyz,
        frame.sun_col.rgb * frame.sun_dir.w,
        frame.sky_col.rgb,
        max(frame.weather.y, cr.wet_sheen),
    );
    lit = mix(lit, vec3<f32>(0.24, 0.14, 0.04), cr.chlorophyll_browning * 0.65);
    lit = mix(lit * cr.porosity_darken, vec3<f32>(0.02), cr.char_blackening) + cr.emissive_rgb;
    let szd = unpack2x16float(s.scale_opacity_fp16.y);
    out_radiance[idx] = vec4<f32>(lit, szd.y * cr.leaf_retention);
}

@compute @workgroup_size(64, 1, 1)
fn cs_trace_flora_splats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qi = gid.x;
    if (qi >= arrayLength(&ray_queries) || qi >= arrayLength(&out_radiance)) {
        return;
    }
    let q = ray_queries[qi];
    let n_omms = arrayLength(&leaf_omms);
    if (n_omms > 0u) {
        let sp = min(bitcast<u32>(q.dir_species.w), n_omms - 1u);
        if (omm64_alpha_skip(leaf_omms[sp].omm2_tri0, q.bary_uv.xyz)) {
            out_radiance[qi] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
            return;
        }
    }
    let n_splats = arrayLength(&splats);
    if (n_splats == 0u) {
        out_radiance[qi] = vec4<f32>(0.0);
        return;
    }
    let ro = q.origin_dist.xyz;
    let rd = normalize(q.dir_species.xyz);
    var best_t = q.origin_dist.w;
    var accum = vec3<f32>(0.0);
    var trans = 1.0;
    let limit = min(n_splats, 64u);
    for (var i = 0u; i < limit; i++) {
        let hit = intersect_relightable_splat(ro, rd, splats[i]);
        if (hit.x > 0.0 && hit.x < best_t && hit.y > 0.01) {
            let lit = relight_flora_splat(
                splats[i],
                -rd,
                frame.sun_dir.xyz,
                frame.sun_col.rgb * frame.sun_dir.w,
                frame.sky_col.rgb,
                frame.weather.y,
            );
            accum += trans * hit.y * lit;
            trans *= (1.0 - hit.y);
            if (trans < 0.02) {
                best_t = hit.x;
                break;
            }
        }
    }
    out_radiance[qi] = vec4<f32>(accum, 1.0 - trans);
}
