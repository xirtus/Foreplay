// What each finish looks like close up. The same rules as src/paint.rs, which the baked light and
// the still pictures use; change both together.
struct Skin {
    base: vec3f, metal: f32, rough: f32, coat: f32, coat_rough: f32, clear: f32, normal: vec3f, through: f32,
}
struct Spot { world: vec3f, own: vec3f, normal: vec3f, seed: u32, px: f32 }

fn bumpy(n: vec3f, p: vec3f, size: f32, much0: f32, px: f32) -> vec3f {
    let much = much0 * (1.0 - smoothstep(0.4, 1.6, px / size));
    if much <= 0.0 { return n; }
    let q = p / size;
    let c = noise(q);
    let g = (vec3f(noise(q + vec3f(0.3, 0.0, 0.0)), noise(q + vec3f(0.0, 0.3, 0.0)), noise(q + vec3f(0.0, 0.0, 0.3))) - c) / 0.3;
    return normalize(n - (g - n * dot(g, n)) * much);
}
fn near(px: f32, size: f32) -> f32 { return 1.0 - smoothstep(0.5, 2.0, px / size); }
fn fine(p: vec3f, f: f32) -> f32 {
    if f <= 0.0 { return 0.5; }
    return noise(p) * f + 0.5 * (1.0 - f);
}
/// ramp that may run downwards
fn ramp(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn skin(color: vec3f, finish: u32, s: Spot) -> Skin {
    let own = f32(s.seed & 0xffffu) / 65535.0;
    let other = f32(s.seed >> 16u) / 65535.0;
    var k = Skin(color, 0.0, 0.6, 0.0, 0.05, 0.0, s.normal, 0.0);
    let w = s.world;
    let broad = fbm(w * 0.9);
    let mid = fbm(w * 6.0);
    let drift = vec3f(own * 31.0);
    switch finish {
        case TILE: {
            k.base *= 0.90 + 0.14 * own;
            k.base = mix(k.base, k.base * vec3f(1.0, 0.95, 0.82), other * 0.6);
            let soot = ramp(0.42, 0.85, broad * 0.75 + mid * 0.35) * 0.34;
            k.base *= 1.0 - soot;
            k.rough = 0.45;
            k.coat = 1.0 - soot * 1.2;
            k.coat_rough = 0.07 + 0.25 * soot;
            k.normal = bumpy(s.normal, w + drift, 0.045, 0.035, s.px);
        }
        case GLAZED: {
            k.base *= 1.0 - 0.25 * ramp(0.5, 0.9, broad);
            k.rough = 0.4; k.coat = 0.6; k.coat_rough = 0.10;
        }
        case MOSAIC: {
            let q = floor(s.own / 0.0165) * 0.731 + drift;
            k.base *= 0.82 + 0.34 * fine(q * 7.7, near(s.px, 0.016));
            k.base *= 1.0 - 0.25 * ramp(0.5, 0.9, broad);
            k.rough = 0.4; k.coat = 0.6; k.coat_rough = 0.12;
        }
        case GROUT, MORTAR: { k.base *= 0.7 + 0.5 * mid; k.rough = 0.95; }
        case CONCRETE, PLATFORM: {
            let grain = fine(w * 240.0, near(s.px, 0.004));
            k.base *= (0.72 + 0.40 * broad + 0.14 * mid) * (0.86 + 0.28 * grain);
            k.rough = 0.88;
            k.normal = bumpy(s.normal, w, 0.006, 0.18, s.px);
            if finish == PLATFORM && s.normal.y > 0.7 {
                let c = floor(w * vec3f(3.1, 0.0, 3.1));
                let at = vec3f(noise(c * 5.17 + 0.5), 0.0, noise(c * 3.71 + 9.5));
                let d = length(w * vec3f(3.1, 0.0, 3.1) - c - (at * 0.7 + 0.15) * vec3f(1.0, 0.0, 1.0)) / 3.1;
                let big = 0.010 + 0.012 * noise(c * 1.93);
                let gum = (1.0 - ramp(big * 0.8, big, d + 0.004 * noise(w * 90.0))) * select(0.0, 1.0, noise(c * 2.37 + 4.0) > 0.42);
                k.base = mix(k.base, vec3f(0.045), gum * 0.85);
                k.rough = 0.62 + 0.25 * mid;
                k.coat = 0.12 * ramp(0.35, 0.7, broad);
                k.coat_rough = 0.35;
            }
        }
        case ASPHALT: {
            let stone = fine(w * 130.0, near(s.px, 0.008));
            k.base *= (0.55 + 0.9 * stone) * (0.75 + 0.5 * broad);
            k.rough = 0.85;
            k.normal = bumpy(s.normal, w, 0.008, 0.45, s.px);
        }
        case ENAMEL: {
            k.base *= 0.95 + 0.08 * mid;
            k.rough = 0.4; k.coat = 1.0; k.coat_rough = 0.06 + 0.10 * ramp(0.45, 0.8, broad);
        }
        case LACQUER: {
            let dust = ramp(0.55, 0.05, s.own.y) * (0.10 + 0.5 * mid) + 0.05 * mid;
            k.base = mix(k.base, vec3f(0.20, 0.17, 0.14), dust * 0.6);
            k.rough = 0.45; k.coat = 1.0 - 0.6 * dust; k.coat_rough = 0.035 + 0.30 * dust;
        }
        case OLD_PAINT, IRON_FRONT: {
            k.base *= 0.86 + 0.22 * broad;
            k.rough = 0.45;
            k.coat = select(0.25, 0.85, finish == OLD_PAINT);
            k.coat_rough = 0.16 + 0.12 * mid;
            k.normal = bumpy(s.normal, w * vec3f(1.0, 0.35, 1.0), 0.012, 0.09, s.px);
            let chip = ramp(0.755, 0.79, fbm(w * 11.0 + 5.0) + 0.10 * noise(w * 60.0));
            k.base = mix(k.base, vec3f(0.12, 0.055, 0.03), chip * select(0.35, 0.75, finish == OLD_PAINT));
            k.coat *= 1.0 - chip;
            if finish == IRON_FRONT {
                let streak = fbm(w * vec3f(5.0, 0.35, 5.0));
                k.base *= 1.0 - 0.38 * ramp(0.45, 0.85, streak) - 0.12 * (1.0 - max(s.normal.y, 0.0)) * mid;
            }
        }
        case STAINLESS, POLISHED: {
            k.metal = 1.0;
            let brush = fine(vec3f(s.own.x * 9.0, s.own.y * 900.0, s.own.z * 900.0) + drift, near(s.px, 0.002));
            k.rough = select(0.16 + 0.10 * mid, 0.27 + 0.12 * broad, finish == STAINLESS) + 0.05 * brush;
            k.base *= 0.90 + 0.12 * brush;
            if finish == STAINLESS {
                let dust = ramp(0.38, 0.9, broad * 0.8 + mid * 0.3) * 0.35;
                k.base = mix(k.base, vec3f(0.16, 0.12, 0.09), dust);
                k.metal = 1.0 - dust;
                k.rough += 0.3 * dust;
            }
        }
        case RAIL_HEAD: { k.metal = 1.0; k.rough = 0.18; }
        case RAIL: {
            let run = ramp(0.86, 0.97, s.normal.y);
            k.base = mix(color * (0.5 + fbm(w * 23.0)), vec3f(0.55, 0.54, 0.52), run);
            k.metal = run; k.rough = 0.9 - 0.68 * run;
        }
        case BALLAST: {
            k.base *= (0.75 + 0.5 * fine(w * 150.0, near(s.px, 0.007))) * (0.7 + 0.6 * broad);
            k.rough = 0.92;
            k.normal = bumpy(s.normal, w, 0.006, 0.25, s.px);
        }
        case GRIMY: {
            let dust = ramp(0.35, 0.8, mid * 0.6 + broad * 0.5);
            k.base = mix(k.base, vec3f(0.075, 0.052, 0.036), dust * (0.35 + 0.5 * max(s.normal.y, 0.0)));
            k.rough = 0.55 + 0.35 * dust;
            k.normal = bumpy(s.normal, w, 0.005, 0.12, s.px);
        }
        case RUST: {
            k.base = color * (0.45 + fbm(w * 23.0));
            k.rough = 0.9;
            k.normal = bumpy(s.normal, w, 0.007, 0.3, s.px);
        }
        case CAST_IRON: {
            k.metal = 0.35; k.rough = 0.55;
            k.base *= 0.75 + 0.5 * mid;
            k.normal = bumpy(s.normal, w, 0.004, 0.15, s.px);
        }
        case RUBBER: { k.rough = 0.75; }
        case MOULDED: {
            k.base *= 0.93 + 0.10 * mid;
            k.rough = 0.42; k.coat = 0.5; k.coat_rough = 0.22;
        }
        case SPECKLED: {
            let f = near(s.px, 0.006);
            let chip = ramp(0.60, 0.66, noise(w * 210.0)) * f + 0.28 * (1.0 - f);
            let chip2 = ramp(0.68, 0.73, noise(w * 170.0 + 40.0)) * f + 0.12 * (1.0 - f);
            k.base = mix(mix(k.base, vec3f(0.42, 0.38, 0.35), chip * 0.8), vec3f(0.45, 0.17, 0.13), chip2 * 0.5);
            k.base *= 0.72 + 0.4 * broad;
            k.rough = 0.5; k.coat = 0.7; k.coat_rough = 0.12 + 0.30 * mid;
        }
        case GLASS_CLEAN: { k.base = vec3f(0.94, 0.97, 0.95) * color; k.rough = 0.02; k.clear = 1.0; }
        case GLASS_OLD: {
            let dust = ramp(0.45, 0.95, broad * 0.7 + fbm(w * vec3f(3.0, 0.6, 3.0)) * 0.5);
            k.base = vec3f(0.86, 0.90, 0.88) * color;
            k.rough = 0.05; k.clear = 1.0 - 0.10 * dust;
            k.normal = bumpy(s.normal, w + drift, 0.35, 0.012, s.px);
        }
        case WOOD, CREOSOTE, BARK: {
            let grain = mix(0.5, fbm(vec3f(s.own.x * 2.2, s.own.y * 55.0, s.own.z * 55.0) + drift * 7.0), near(s.px, 0.01));
            k.base *= (0.60 + 0.75 * grain) * (0.85 + 0.3 * own);
            k.rough = 0.9;
            if finish == WOOD { k.rough = 0.5; k.coat = 0.45; k.coat_rough = 0.25; }
            k.normal = bumpy(s.normal, w, 0.010, 0.10, s.px);
        }
        case GRANITE, BLUESTONE: {
            let speck = fine(w * 330.0, near(s.px, 0.004));
            let salt = select(0.25, 0.7, finish == GRANITE);
            k.base *= (1.0 - salt * 0.5 + salt * speck) * (0.78 + 0.34 * own) * (0.80 + 0.35 * broad);
            k.rough = 0.68 - 0.2 * ramp(0.4, 0.8, mid);
            k.normal = bumpy(s.normal, w, 0.014, 0.20, s.px);
        }
        case BRICK: {
            k.base *= 0.66 + 0.62 * own;
            k.base = mix(k.base, vec3f((k.base.x + k.base.y + k.base.z) / 3.0) * 0.6, 0.45 * ramp(0.55, 0.95, other));
            let soot = ramp(0.4, 0.9, fbm(w * vec3f(0.8, 0.25, 0.8))) * 0.4;
            k.base *= (1.0 - soot) * (0.80 + 0.4 * fine(w * 60.0, near(s.px, 0.016)));
            k.rough = 0.92;
            k.normal = bumpy(s.normal, w, 0.007, 0.25, s.px);
        }
        case BRICKWORK: {
            let u = select(w.z, w.x, abs(s.normal.z) > abs(s.normal.x));
            let row = floor(w.y / 0.067);
            let q = u / 0.213 + 0.5 * (row - 2.0 * floor(row * 0.5));
            let cu = fract(q) * 0.213;
            let cv = (w.y / 0.067 - row) * 0.067;
            let f = near(s.px, 0.05);
            let joint = (1.0 - ramp(0.004, 0.007, min(min(cu, 0.213 - cu), min(cv, 0.067 - cv)))) * f * f + 0.18 * (1.0 - f);
            let soot = ramp(0.35, 0.9, fbm(w * vec3f(0.7, 0.18, 0.7))) * 0.5;
            let years = fbm(vec3f(u * 0.22 + own * 90.0, w.y * 0.35, 3.0));
            let rows = noise(vec3f(own * 70.0, w.y * 2.3, u * 0.08));
            k.base *= (0.42 + 0.62 * fine(vec3f(floor(q) * 0.617 + own * 50.0, row * 0.731, 0.5) * 7.3, f)) * (0.62 + 0.55 * years + 0.25 * rows) * (1.0 - soot);
            k.base = mix(k.base, vec3f(0.22, 0.20, 0.175), joint * 0.8);
            k.base *= 1.0 - 0.30 * ramp(0.50, 0.85, fbm(vec3f(u * 2.6, w.y * 0.10, own * 40.0)));
            k.rough = 0.93;
            k.normal = bumpy(s.normal, w, 0.007, 0.25, s.px);
        }
        case PRINT: { k.rough = 0.35; k.coat = 0.5; k.coat_rough = 0.12; }
        case PLASTER: {
            let peel = ramp(0.70, 0.76, fbm(w * 1.7) + 0.1 * noise(w * 25.0));
            k.base *= 0.80 + 0.25 * broad;
            k.base = mix(k.base, vec3f(0.30, 0.26, 0.21), peel * 0.6);
            k.rough = 0.8;
        }
        case CLOTH: { k.base *= 0.85 + 0.3 * mid; k.rough = 0.95; }
        case LEAF: { k.base *= 0.75 + 0.5 * noise(w * 14.0); k.rough = 0.45; k.through = 0.45; }
        case EARTH: { k.base *= 0.5 + 0.9 * mid; k.rough = 0.95; }
        case FAIENCE: {
            k.base *= 0.86 + 0.20 * own;
            k.base = mix(k.base, k.base * vec3f(1.0, 0.93, 0.78), other * 0.55);
            k.base *= 0.95 + 0.10 * mid;
            k.rough = 0.42; k.coat = 1.0; k.coat_rough = 0.045 + 0.05 * mid;
            k.normal = bumpy(s.normal, w + drift, 0.05, 0.030, s.px);
        }
        case MARBLE: {
            let warp = vec3f(fbm(w * 3.1 + drift), fbm(w * 3.1 + 17.0), fbm(w * 3.1 + 5.0)) * 1.5;
            let vein = abs(fbm(w * 2.3 + warp + drift) - 0.5);
            let hair = abs(fbm(w * 7.0 + warp * 2.0 + drift) - 0.5);
            k.base *= 0.90 + 0.16 * broad;
            k.base = mix(k.base, k.base * k.base * 0.55, 0.75 * ramp(0.035, 0.0, vein) + 0.40 * ramp(0.03, 0.0, hair) * near(s.px, 0.01));
            k.rough = 0.5; k.coat = 0.85; k.coat_rough = 0.10 + 0.06 * mid;
        }
        case BRASS: {
            k.metal = 1.0;
            let dull = ramp(0.42, 0.85, mid * 0.7 + broad * 0.4);
            k.base = mix(k.base, k.base * vec3f(0.62, 0.50, 0.40), dull * 0.6);
            k.rough = 0.20 + 0.16 * dull;
        }
        case GILT: {
            k.metal = 1.0;
            k.base *= 0.80 + 0.28 * fine(w * 47.0, near(s.px, 0.02));
            k.rough = 0.30; k.coat = 0.5; k.coat_rough = 0.10;
            k.normal = bumpy(s.normal, w, 0.011, 0.16, s.px);
        }
        case VARNISH, VARNISH_UP: {
            let q = select(s.own.yxz, s.own, finish == VARNISH) + drift * 3.0;
            let flame = fbm(vec3f(q.x * 0.9, q.y * 9.0, q.z * 9.0) + fbm(q * vec3f(1.4, 5.0, 5.0)) * 1.6);
            let pore = fine(vec3f(q.x * 34.0, q.y * 760.0, q.z * 760.0), near(s.px, 0.003));
            let ribbon = noise(vec3f(q.x * 6.0, q.y * 48.0, q.z * 48.0));
            k.base *= (0.52 + 0.72 * flame + 0.22 * ribbon) * (0.84 + 0.30 * pore) * (0.88 + 0.24 * own);
            k.rough = 0.42; k.coat = 0.95; k.coat_rough = 0.055 + 0.05 * broad;
            k.normal = bumpy(s.normal, w, 0.03, 0.022, s.px);
        }
        case CANE: {
            let a = abs(s.normal);
            let flat_ = a.y > max(a.x, a.z);
            let cross_ = !flat_ && a.x > a.z;
            let u = select(s.own.x, s.own.y, cross_);
            let v = select(s.own.y, s.own.z, flat_ || cross_);
            let p = u / 0.0068; let q = v / 0.0068;
            let i = floor(p); let j = floor(q);
            let t = i + j;
            let over = t - 3.0 * floor(t / 3.0) < 1.5;
            let across = select(p - i, q - j, over);
            let along = select(q - j, p - i, over);
            let id = select(i + 91.0, j, over);
            let f = near(s.px, 0.0068);
            let c1 = across * 2.0 - 1.0; let c2 = along * 2.0 - 1.0;
            let dip = 1.0 - c2 * c2 * c2 * c2 * 0.5;
            k.base *= (0.35 + 0.80 * sqrt(max(1.0 - c1 * c1, 0.0)) * dip) * f + 0.93 * (1.0 - f);
            k.base *= 0.84 + 0.30 * noise(vec3f(id * 7.31, select(q, p, over) * 0.13, 2.0)) + 0.06 * mid;
            let tu = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), cross_);
            let tw = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), flat_ || cross_);
            k.normal = normalize(s.normal + select(tu, tw, over) * c1 * 0.55 * f);
            k.rough = 0.45; k.coat = 0.6; k.coat_rough = 0.16;
        }
        case LEATHER: {
            k.base *= 0.75 + 0.4 * mid;
            k.rough = 0.5; k.coat = 0.35; k.coat_rough = 0.28;
            k.normal = bumpy(s.normal, w, 0.0022, 0.25, s.px);
        }
        case JEWEL: {
            // its own light; level.wgsl adds the gloss
            let q = w + drift;
            let streak = fbm(q * vec3f(9.0, 9.0, 26.0) + fbm(q * 5.0) * 2.5);
            k.base = color * (0.42 + 1.15 * streak) * (0.72 + 0.56 * own);
            k.coat = 1.0; k.coat_rough = 0.06;
            return k;
        }
        default: {}
    }
    k.base = clamp(k.base, vec3f(0.0), vec3f(0.96));
    return k;
}
