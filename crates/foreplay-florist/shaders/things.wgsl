// SPDX-License-Identifier: MPL-2.0
// Colours everything that is placed. Pasted after scene, rock_look and reef_look.
struct Skin {
    dye: vec4f,        // picked colour, w: 1 when there is one
    what: vec4u,       // look (0 paint, 1 rock, 2 reef, 3 turf), code
    how: vec4f,        // rough, glow, mean light of its natural colour
};
@group(3) @binding(0) var<storage, read> skins: array<Skin>;
@group(3) @binding(1) var<uniform> sc: Scene;
struct GBufferOut { @location(0) albedo: vec4f, @location(1) normal: vec4f };

struct Fine { tone: f32, bump: vec3f, rough: f32 };
fn seen(w: f32, px: f32) -> f32 { return smoothstep(1.0, 3.5, w / px); }

// The grain of a stuff, which is too fine for the mesh. `p` in metres.
fn grain(code: u32, p: vec3f, px: f32) -> Fine {
    var f = Fine(1.0, vec3f(0.0), 0.0);
    let far = 1.0 + 0.10 * rock_n(p * 0.9) + 0.06 * rock_n(p * 3.7);
    switch code {
        case 1u: {                                                      // bark: long plates with cracks between
            let q = p * vec3f(17.0, 3.1, 17.0) + 0.8 * vec3f(rock_n(p * 5.0), 0.0, rock_n(p * 5.0 + 7.0));
            let a = rock_nd(q); let b = rock_nd(q * vec3f(3.1, 2.2, 3.1) + 5.0);
            let k = seen(0.06, px); let k2 = seen(0.02, px);
            let crack = 1.0 - smoothstep(0.02, 0.22, abs(a.w));
            f.tone = far * (1.0 - 0.55 * crack * k) * (1.0 + 0.30 * b.w * k2);
            f.bump = (a.xyz * sign(a.w) * 0.30 * k + b.xyz * 0.14 * k2);
        }
        case 2u: { f.tone = 1.0 + 0.10 * rock_n(p * 40.0) * seen(0.03, px); }
        case 3u, 9u: {                                                  // stone, plaster
            let fine = select(0.5, 1.0, code == 3u);
            let a = rock_nd(p * 26.0); let b = rock_nd(p * 110.0);
            f.tone = far * (1.0 + fine * (0.10 * a.w * seen(0.04, px) + 0.13 * b.w * seen(0.009, px)));
            f.bump = fine * (a.xyz * 0.10 * seen(0.04, px) + b.xyz * 0.12 * seen(0.009, px));
        }
        case 5u: {
            let a = rock_nd(p * vec3f(60.0, 60.0, 60.0));
            f.tone = far * (1.0 + 0.18 * a.w * seen(0.016, px)); f.bump = a.xyz * 0.10 * seen(0.016, px);
        }
        case 6u: {                                                      // wood
            let a = rock_nd(p * vec3f(70.0, 9.0, 70.0));
            f.tone = far * (1.0 + 0.22 * a.w * seen(0.014, px)); f.bump = a.xyz * vec3f(0.12, 0.02, 0.12) * seen(0.014, px);
        }
        case 7u: { f.tone = 1.0 + 0.07 * rock_n(p * 6.0); f.rough = 0.12 * rock_n(p * 9.0); }
        case 10u: {
            let a = rock_nd(p * 420.0);
            f.tone = far * (1.0 + 0.2 * a.w * seen(0.0024, px)); f.bump = a.xyz * 0.12 * seen(0.0024, px);
        }
        case 11u: {                                                     // fur
            let a = rock_nd(p * vec3f(330.0, 60.0, 60.0));
            f.tone = far * (1.0 + 0.36 * a.w * seen(0.003, px)); f.bump = a.xyz * vec3f(0.25, 0.05, 0.05) * seen(0.003, px);
        }
        case 12u: {                                                     // earth with small stones in it
            let a = rock_nd(p * 13.0); let b = rock_nd(p * 47.0);
            let g = rock_grains(p * 34.0);
            let stone = smoothstep(0.62, 0.7, g.w) * seen(0.03, px);
            f.tone = far * (1.0 + 0.16 * a.w * seen(0.08, px) + 0.20 * b.w * seen(0.02, px)) * (1.0 + 0.45 * stone);
            f.bump = a.xyz * 0.16 * seen(0.08, px) + b.xyz * 0.17 * seen(0.02, px);
        }
        case 13u: {
            let a = rock_nd(p * vec3f(120.0, 14.0, 120.0));
            f.tone = far * (1.0 + 0.5 * a.w * seen(0.008, px)); f.bump = a.xyz * vec3f(0.3, 0.04, 0.3) * seen(0.008, px);
        }
        case 14u: {                                                     // asphalt: chips in tar
            let a = rock_nd(p * 95.0); let b = rock_nd(p * 230.0);
            let chip = smoothstep(0.12, 0.34, a.w) * seen(0.011, px);
            f.tone = far * (1.0 + 0.9 * chip + 0.25 * b.w * seen(0.004, px));
            f.bump = a.xyz * 0.20 * seen(0.011, px);
        }
        default: {}
    }
    return f;
}

fn scatter_gbuffer(s: ScatterSurface, n0: vec3f) -> GBufferOut {
    let skin = skins[s.material];
    let dist = distance(sc.eye.xyz, s.world_pos);
    let px = max(dist * sc.eye.w, 1e-5);
    let p = s.local_pos * s.scale;
    var n = n0;
    var c = vec3f(s.uv, s.aux);
    var rough = skin.how.x;
    if (skin.what.x == 1u) {
        let r = rock_look(RockAt(p, n, vec3f(0.0, 1.0, 0.0), max(p.y, 0.0) + 0.05, s.uv.x, s.uv.y, s.aux, skin.what.y, s.seed & 1023u, px, 0.45, 0.25, vec3f(0.10, 0.075, 0.05)));
        c = r.albedo; n = r.normal; rough = r.rough;
    } else if (skin.what.x == 2u) {
        let r = reef_look(ReefAt(p, n, vec3f(0.0, 1.0, 0.0), s.uv.x, s.uv.y, s.aux, skin.what.y, s.seed & 1023u, px, 0.9, vec3f(0.47, 0.38, 0.25)));
        if (r.cover < 0.5) { discard; }
        c = r.albedo; n = r.normal; rough = r.rough;
    } else if (skin.what.x == 0u) {
        let f = grain(skin.what.y, p, px);
        c *= max(f.tone, 0.0);
        n = normalize(n - (f.bump - n * dot(n, f.bump)));
        rough = clamp(rough + f.rough, 0.04, 1.0);
    } else {
        // the grass that grows by itself takes the tone of the ground it stands on
        let g = vec3f(vec3u(s.seed, s.seed >> 8u, s.seed >> 16u) & vec3u(255u)) / 255.0;
        c = mix(c, g * g * luma(c) / max(luma(g * g), 0.02), 0.45) * 1.25;
    }
    if (skin.dye.w > 0.5) { c = skin.dye.rgb * clamp(luma(c) / max(skin.how.z, 0.004), 0.0, 2.6); }
    c *= 1.0 + s.a;
    return GBufferOut(vec4f(clamp(c, vec3f(0.0), vec3f(1.0)), rough), vec4f(n, skin.how.y * 0.95 + 2.0 * round(s.sat)));
}
