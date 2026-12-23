// Tessera's plants and litter in Fernbank's light: after scatter.wgsl, undergrowth.wgsl and
// common.wgsl (whose globals sit in group 3 here).

struct GBufferOut {
    @location(0) hdr: vec4f,
};

// `shade` of common.wgsl without its mirrored sky: trees stand between the woods' floor and the
// sky, and leaves seen edge on would shine blue.
fn floor_light(m: Surface, p: vec3f, v: vec3f, sun: f32) -> vec3f {
    let s = alive_surface(m, p);
    let l = sun_dir();
    let nl = dot(s.n, l);
    let sunc = sun_radiance() * sun / PI;
    var col = s.albedo * sunc * max(nl, 0.0);
    // light through leaves
    let back = pow(clamp(dot(-v, l), 0.0, 1.0), 3.0) * 0.6 + 0.35 * clamp(-nl, 0.0, 1.0);
    col += s.albedo * s.transl * sunc * back * vec3f(1.0, 1.05, 0.7);
    // under trees the light from above has been through leaves
    let above = vec3f(0.36, 0.46, 0.50) * 1.05;
    let below = vec3f(0.22, 0.20, 0.15) * 0.55;
    col += s.albedo * mix(below, above, s.n.y * 0.5 + 0.5) * alive_ambient() * s.ao;
    return col + alive_lamps(s, p, v);
}

fn scatter_gbuffer(s: ScatterSurface, n: vec3f) -> GBufferOut {
    let p = s.world_pos;
    let v = normalize(g.cam_pos.xyz - p);
    let c = undergrowth_colour(s);
    let leafy = s.material == 5u || s.material == 6u;
    var m: Surface;
    m.albedo = c.rgb;
    if (leafy) {
        // real leaves are greyer and yellower than the models, no two plants alike
        let grey = luminance(c.rgb);
        m.albedo = mix(vec3f(grey), c.rgb, 0.72) * mix(vec3f(1.25, 1.02, 1.0), vec3f(0.85, 0.95, 1.15), h1(s.seed ^ 5u));
    }
    if (s.material == 2u) {
        // most leaves are last year's
        m.albedo = mix(c.rgb, c.rgb * vec3f(0.50, 0.50, 0.55), step(0.3, h1(s.seed ^ 77u)));
    }
    // small things take some of the ground's normal, or they glitter
    m.n = normalize(n + terrain_n(p.xz) * select(0.8, 0.5, leafy));
    m.rough = 0.9;
    m.metal = 0.0;
    m.ao = 0.25 + 0.75 * c.a;
    if (s.proto >= FERN_FIRST && s.proto < FERN_END) {
        // little sky reaches the heart of a fern, or the lower fronds near the ground
        let out_of_heart = smoothstep(0.03, 0.55, length(s.local_pos) * s.scale);
        let off_ground = smoothstep(0.0, 0.4, p.y - terrain_h(p.xz));
        m.ao *= (0.3 + 0.7 * out_of_heart) * (0.45 + 0.55 * off_ground);
    }
    m.transl = select(select(0.0, 0.25, s.material == 1u || s.material == 2u), 0.7, leafy);
    m.emissive = vec3f(0.0);
    m.spec = 0.0;
    var o: GBufferOut;
    o.hdr = vec4f(apply_fog(floor_light(m, p, v, shadow_at(p, m.n) * cloud_shadow(p)), p), 1.0);
    return o;
}
