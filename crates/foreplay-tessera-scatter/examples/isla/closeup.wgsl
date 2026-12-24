// SPDX-License-Identifier: MPL-2.0
// What the ground of the island is made of when the eyes are near it: the stones of Causeway's
// asphalt, broomed and broken pavement, the clods and leaves of foreplay-soil, and what grows on it.

// How far a place is from the nearest border between cells one metre wide, with wandering borders.
fn crack_way(p: vec2f) -> f32 {
    let q = p + 0.10 * vec2f(vn(vec3f(p * 3.0, 1.0)), vn(vec3f(p * 3.0, 9.0))) + 0.03 * vec2f(vn(vec3f(p * 13.0, 2.0)), vn(vec3f(p * 13.0, 5.0)));
    let i = floor(q); let f = q - i;
    var a = 8.0; var b = 8.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let g = vec2f(f32(x), f32(y));
            let d = length(g + soil_h22(i + g) - f);
            if (d < a) { b = a; a = d; } else if (d < b) { b = d; }
        }
    }
    return 0.5 * (b - a);
}

// Depth and colour share of a crack `wide` metres across, `way` metres from its middle.
fn split(way: f32, wide: f32, px: f32) -> f32 {
    return (1.0 - smoothstep(0.5 * wide, 0.5 * wide + max(px, 0.002), way)) * clamp(wide / px, 0.0, 1.0);
}

// No roller and no mason ever made anything level: metres up, over some paces.
fn sag(p: vec2f) -> f32 {
    return 0.014 * vn(vec3f(p * 0.45, 3.0)) + 0.006 * vn(vec3f(p * 1.7, 6.0));
}

fn road_cracks(p: vec2f, px: f32) -> f32 {
    let tired = smoothstep(0.30, 0.60, vn(vec3f(p * 0.23, 21.0)));
    let long_ = split(crack_way(p * 0.33) * 3.0, 0.009, px) * smoothstep(-0.35, 0.1, vn(vec3f(p * 0.09, 2.0)));
    let net = split(crack_way(p * 8.0 + 7.0) * 0.125, 0.0035, px) * tired;
    return max(long_, net);
}

fn tilted(n0: vec3f, dx: f32, dz: f32) -> vec3f { return normalize(n0 - vec3f(dx, 0.0, dz)); }

fn close_road(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, near: f32, px: f32) {
    let p = s.world_pos.xz;
    let across = abs(fract(s.uv.x / 3.4) - 0.5) * 3.4;
    let load = 0.20 + 0.65 * smoothstep(0.55, 0.05, abs(across - 0.80));
    let ravel = 0.05 + 0.55 * smoothstep(0.1, 0.6, vn(vec3f(p * 0.7, 4.0)));
    let laid = Laid(0.011, 0.0024, 0.55 + 0.3 * vn(vec3f(p * 0.11, 8.0)), 7u);
    let b = asphalt(p, px, load, ravel, laid);
    let crack = road_cracks(p, px);
    // slopes: the lie of the road, then its stones while they can be told apart
    let e = 0.10;
    var dx = (sag(p + vec2f(e, 0.0)) - sag(p - vec2f(e, 0.0))) / (2.0 * e);
    var dz = (sag(p + vec2f(0.0, e)) - sag(p - vec2f(0.0, e))) / (2.0 * e);
    let fine = smoothstep(0.0045, 0.0020, px);
    if (fine > 0.0) {
        let d = max(px, 0.0006);
        dx += fine * clamp((asphalt(p + vec2f(d, 0.0), px, load, ravel, laid).h - b.h) / d, -0.9, 0.9);
        dz += fine * clamp((asphalt(p + vec2f(0.0, d), px, load, ravel, laid).h - b.h) / d, -0.9, 0.9);
    }
    (*o).n = normalize(mix((*o).n, tilted(n0, dx, dz), near));
    let painted = smoothstep(0.25, 0.40, (*o).albedo.g);
    let age = 0.80 + 0.45 * vn(vec3f(p * 0.5, 12.0));
    var c = b.c * age * vec3f(0.90, 0.97, 1.07);
    // trenches cut and closed again, darker and smoother, with a sealed rim
    let q = vec2f(s.uv.x * 0.42, s.uv.y * 0.085) + 0.02 * vn(vec3f(p * 1.5, 3.0));
    let cut = soil_h32(floor(q) + 11.0); let in_cut = abs(fract(q) - 0.5);
    let rim = 0.5 * vec2f(0.45 + 0.5 * cut.y, 0.25 + 0.7 * cut.z) - in_cut;
    let mended = step(0.80, cut.x) * step(0.0, min(rim.x, rim.y));
    c = mix(c, c * vec3f(0.52, 0.53, 0.56), mended);
    c = mix(c, vec3f(0.010), mended * (1.0 - smoothstep(0.0, 0.02, min(rim.x, rim.y * 5.0))) * 0.7);
    // oil down the middle of the lane, rubber where they brake
    c *= 1.0 - 0.35 * smoothstep(0.55, 0.0, across) * smoothstep(-0.2, 0.5, vn(vec3f(p * 1.1, 51.0)));
    // paint is gone from the hollows and from the tops the tyres reach
    c = mix(c, (*o).albedo, painted * smoothstep(-0.0024, -0.0012, b.h));
    c = mix(c, vec3f(0.012, 0.011, 0.010), crack * 0.70);
    // sand and leaves the wind left in the cracks and hollows
    c = mix(c, vec3f(0.17, 0.14, 0.10) * (0.8 + 0.3 * vn(vec3f(p * 90.0, 1.0))), 0.35 * smoothstep(0.25, 0.75, vn(vec3f(p * 1.3, 31.0))) * smoothstep(-0.0012, -0.0030, b.h));
    (*o).albedo = mix((*o).albedo, c, near);
    (*o).rough = mix((*o).rough, b.rough, near);
    (*o).occ *= 1.0 - 0.6 * crack * near;
}

fn close_pavement(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, near: f32, px: f32) {
    let p = s.world_pos.xz;
    let side = 1.52;
    let q = p / side + 0.012 * vec2f(vn(vec3f(p * 1.1, 2.0)), vn(vec3f(p * 1.1, 7.0)));
    let id = floor(q); let f = abs(fract(q) - 0.5);
    let own = soil_h32(id + 3.0);
    // every flag has sunk its own way
    let tilt = (own.xy - 0.5) * 0.045;
    let way = (0.5 - max(f.x, f.y)) * side;
    let joint = split(way, 0.012 + 0.010 * own.z, px);
    var crack = 0.0;
    if (own.z > 0.62) { crack = split(crack_way(p * 0.8 + own.xy * 9.0) * 1.25, 0.004, px); }
    let brush = vn(vec3f(p.x * 420.0, p.y * 30.0, own.x * 9.0)) * keep(0.003, px);
    let grit = vn(vec3f(p * 900.0, 3.0)) * keep(0.0012, px);
    var c = mix(vec3f(0.27, 0.255, 0.23), vec3f(0.37, 0.355, 0.325), own.x) * (0.92 + 0.07 * brush + 0.10 * grit + 0.12 * vn(vec3f(p * 1.4, own.y * 7.0)));
    // flags mended with another mix, drips, old gum, rust
    c = mix(c, vec3f(0.20, 0.195, 0.19), step(0.90, own.y) * 0.6);
    c = mix(c, vec3f(0.095, 0.088, 0.078), 0.35 * smoothstep(0.15, 0.65, vn(vec3f(p * 0.9, 14.0))));
    let gum = soil_cells(p * 1.9, 1.0);
    c = mix(c, vec3f(0.060, 0.057, 0.055), step(gum.x, 0.018 + 0.02 * gum.y) * step(0.55, gum.y) * 0.8);
    // earth, moss and small weeds hold on in the joints
    let green = smoothstep(-0.1, 0.4, vn(vec3f(p * 0.8, 41.0)));
    let fill = mix(vec3f(0.075, 0.058, 0.040), vec3f(0.050, 0.085, 0.018), green) * (0.8 + 0.4 * vn(vec3f(p * 300.0, 2.0)) * keep(0.003, px));
    c = mix(c, fill, joint);
    c = mix(c, vec3f(0.035, 0.030, 0.026), crack * 0.85);
    let edge = smoothstep(0.035, 0.006, way) * sign(fract(q) - 0.5).x;
    let edge2 = smoothstep(0.035, 0.006, way) * sign(fract(q) - 0.5).y;
    let on_x = step(f.y, f.x);
    let n = tilted(n0, tilt.x + 0.10 * grit + 0.05 * brush - 0.35 * edge * on_x, tilt.y + 0.10 * grit - 0.35 * edge2 * (1.0 - on_x));
    (*o).n = normalize(mix((*o).n, n, near * step(0.6, n0.y)));
    (*o).albedo = mix((*o).albedo, c, near);
    (*o).rough = mix((*o).rough, 0.88, near);
    (*o).occ *= 1.0 - 0.5 * max(joint, crack) * near;
}

// `plants` and `trodden`, 0 to 1 each.
fn close_earth(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, plants: f32, trodden: f32, near: f32, px: f32) {
    let p = s.world_pos;
    let patchy = vn(vec3f(p.xz * 0.55, 5.0));
    let bare = clamp(trodden + 0.45 * smoothstep(0.30, 0.65, patchy) * (1.0 - 0.5 * plants), 0.0, 1.0);
    var m: SoilMix;
    m.moss = 0.10 * plants * smoothstep(0.0, 0.4, vn(vec3f(p.xz * 1.9, 9.0)));
    m.litter = (1.0 - bare) * (0.10 + 0.30 * smoothstep(0.0, 0.5, vn(vec3f(p.xz * 0.31, 17.0))));
    let rest = 1.0 - m.moss - m.litter;
    m.humus = rest * 0.35 * (1.0 - bare);
    m.subsoil = rest * 0.20 * trodden;
    m.topsoil = rest - m.humus - m.subsoil;
    m.turned = 0.0; m.stone = 0.0;
    m.moss_depth = 0.015; m.litter_depth = 0.010; m.organic = 0.6; m.loft = 1.0;
    let e = soil_look(p, n0, m, px);
    // the short, dense grass between the blades that stand by themselves
    let blade = vn(vec3f(p.x * 260.0 + 9.0 * vn(vec3f(p.xz * 14.0, 1.0)), p.z * 260.0, 2.0)) * keep(0.004, px);
    let tone = 0.5 + 0.5 * vn(vec3f(p.xz * 0.8, 23.0));
    let green = mix(vec3f(0.060, 0.100, 0.022), vec3f(0.140, 0.155, 0.048), tone) * (0.85 + 0.5 * blade);
    let grown = plants * (1.0 - bare) * smoothstep(-0.75, 0.05, vn(vec3f(p.xz * 4.5, 3.0)) + 0.35 * blade);
    // town earth is greyer than a wood's: dust, ash and mortar are in it
    let earth = mix(e.albedo, vec3f(dot(e.albedo, vec3f(0.33))) * vec3f(1.12, 1.0, 0.84), 0.45);
    let c = mix(earth * (0.55 + 0.45 * e.cavity), green, 0.88 * grown);
    let h = 0.10;
    let dx = 2.6 * (sag(p.xz + vec2f(h, 0.0)) - sag(p.xz - vec2f(h, 0.0))) / (2.0 * h);
    let dz = 2.6 * (sag(p.xz + vec2f(0.0, h)) - sag(p.xz - vec2f(0.0, h))) / (2.0 * h);
    let n = tilted(normalize(e.normal + vec3f(0.35 * blade * grown, 0.0, 0.25 * blade * grown)), dx, dz);
    (*o).n = normalize(mix((*o).n, n, near));
    (*o).albedo = mix((*o).albedo, c, near);
    (*o).rough = mix((*o).rough, e.rough, near);
}

// Light goes through a blade, so it is as bright as the meadow and not as its own flank.
fn lit_side(s: ScatterSurface, n: vec3f) -> vec3f {
    if (s.material >= 50u && s.material < 63u) { return normalize(vec3f(0.45 * n.x, 1.0, 0.45 * n.z)); }
    return n;
}

fn close_up(o: ptr<function, Look>, s: ScatterSurface, n0: vec3f, dist: f32) {
    if (s.material >= 50u && s.material < 63u) {                 // plants and litter of `yard.rs`
        var u = s; u.material = s.material - 50u;
        let c = undergrowth_colour(u);
        (*o).albedo = c.rgb * 0.80; (*o).occ = clamp(c.a, 0.45, 1.0); (*o).rough = 0.72; (*o).n = n0;
        // no two tufts are the same green, and some have dried
        if (u.material == 7u) { (*o).albedo *= mix(vec3f(0.75, 0.80, 0.80), vec3f(1.35, 1.10, 1.05), vnoise(s.world_pos * vec3f(0.7, 0.0, 0.7)) * 0.6 + 0.4 * h1(s.seed)); }
        return;
    }
    if (dist > 60.0 || n0.y < 0.5) { return; }
    let v = (frame.cam_pos_proj_scale.xyz - s.world_pos) / dist;
    // what one pixel covers, longer where the look is flat along the ground
    let px = max(dist / frame.cam_pos_proj_scale.w / sqrt(max(dot(n0, v), 0.06)), 0.0002);
    let near = smoothstep(60.0, 26.0, dist);
    if (s.material == 35u) { close_road(o, s, n0, near, px); }
    else if (s.material == 36u) { close_pavement(o, s, n0, near, px); }
    else if (s.material == 39u) { close_earth(o, s, n0, 0.85, 0.0, near, px); }
    else if (s.material == 45u) { close_earth(o, s, n0, clamp(s.uv.x, 0.0, 1.0), clamp(s.uv.y, 0.0, 1.0), near * (1.0 - clamp(s.aux, 0.0, 1.0)) * smoothstep(3.0, 5.0, s.world_pos.y), px); }
}
