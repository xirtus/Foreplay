// SPDX-License-Identifier: MPL-2.0
// What each thing in the demo forest is made of. VIEW is set by the demo program:
// 0 = picture, 1 = detail level as colour, 2 = one colour per object.

fn lod_colour(l: u32) -> vec3f {
    if (l == 0u) { return vec3f(0.95, 0.22, 0.10); }
    if (l == 1u) { return vec3f(0.98, 0.62, 0.06); }
    if (l == 2u) { return vec3f(0.25, 0.75, 0.18); }
    if (l == 3u) { return vec3f(0.06, 0.45, 0.85); }
    return vec3f(0.40, 0.16, 0.75);
}

// Trodden plants and leaves: mud and water pressed into them.
fn scatter_material(s: ScatterSurface) -> vec4f {
    let c = forest_material(s);
    let soft = s.material == 1u || s.material == 2u || (s.material >= 5u && s.material <= 8u);
    if (!soft || VIEW != 0u) { return c; }
    let trod = smoothstep(0.25, 0.75, scatter_ground(s.world_pos.xz).wear);
    return vec4f(mix(c.rgb, c.rgb * vec3f(0.50, 0.42, 0.42) + vec3f(0.005, 0.003, 0.001), trod), mix(c.a, 0.75 * c.a, trod));
}

fn forest_material(s: ScatterSurface) -> vec4f {
    if (VIEW == 1u) { return vec4f(lod_colour(s.lod) * (0.75 + 0.25 * h1(s.seed)), 0.9); }
    if (VIEW == 2u) {
        let r = h1(s.seed);
        return vec4f(0.45 + 0.42 * cos(6.2832 * (r + vec3f(0.0, 0.33, 0.67))), 0.9);
    }
    let r = h1(s.seed);
    let w = s.world_pos;
    let area = vnoise3(w * 1.7 + 3.0);
    switch s.material {
        case 0u: {                                             // forest floor
            let cam = frame.cam_pos_proj_scale;
            let away = distance(w, cam.xyz);
            let far = smoothstep(1.5, 4.5, away);
            // Matsynth's forest soil, told what the ground map says happened here
            let g = scatter_ground(w.xz);
            let grown = clamp(s.aux + g.growth, 0.0, 1.0) * (1.0 - 0.8 * smoothstep(0.4, 1.0, g.wear));
            // the moss itself is real tufts: here is only the green between them, and where
            // that is all there is, the soil is not worked out
            let green = min(grown / 0.85, 1.0);
            var c = moss_colour(area, mix(0.42, 0.75, far) * (0.6 + 0.8 * vnoise3(w * 90.0)), 0.5);
            if (green < 1.0) {
                let e = earth_look(EarthAt(w, -g.height, s.normal, away / cam.w, EARTH_FOREST, g.loose, max(g.sat, 0.35), g.film, g.wear, 0.0));
                scatter_normal = normalize(mix(e.normal, s.normal, green));
                c = mix(e.albedo, c, green);
            }
            // plants shade the floor between them, open soil sees the sky
            let open = max(smoothstep(0.3, 0.9, g.wear), smoothstep(1.0, 8.0, g.loose));
            return vec4f(c, mix(mix(0.45, 0.8, far), 0.85, open) * mix(1.0, 0.45, smoothstep(0.01, 0.14, -g.height)));
        }
        case 3u: {                                             // RockForge granite, long in the damp wood
            let cam = frame.cam_pos_proj_scale;
            let k = rock_look(RockAt(w, s.normal, vec3f(0.0, 1.0, 0.0), s.local_pos.y * s.scale, s.uv.x, s.uv.y, s.aux, 0u,
                s.seed & 1023u, distance(w, cam.xyz) / cam.w, 0.55, 0.40, vec3f(0.050, 0.032, 0.018)));
            scatter_normal = k.normal;
            return vec4f(k.albedo * mix(0.45, 0.85, s.aux), 0.95 * s.aux * s.aux);
        }
        case 4u: {                                             // pebbles
            let c = mix(vec3f(0.19, 0.175, 0.155), vec3f(0.27, 0.20, 0.145), r) * (0.55 + 0.7 * h1(s.seed + 7u));
            return vec4f(c * (0.7 + 0.6 * vnoise3(s.local_pos * 700.0)), 0.6);
        }
        case 10u: {                                            // bark, moss climbing from the roots
            let p = s.local_pos;
            let streak = fbm3(p * vec3f(26.0, 5.0, 26.0));
            var c = mix(vec3f(0.040, 0.029, 0.021), vec3f(0.150, 0.115, 0.085), streak) * (0.5 + 0.7 * s.aux);
            let climb = smoothstep(1.3, 0.0, p.y + (vnoise3(p * vec3f(6.0, 2.5, 6.0)) - 0.5) * 1.6);
            c = mix(c, moss_colour(area, 0.45 + 0.5 * vnoise3(p * 70.0), r), climb * 0.9);
            return vec4f(c, 0.75 * s.aux);
        }
        default: { return undergrowth_colour(s); }
    }
}
