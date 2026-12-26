//! Small fittings give the room kits their use, age, and human scale.

use super::{Builder, metal, plaster, stone, wood};
use crate::mesh::{Paint, Rng, mat};
use bevy_math::{Mat4, Quat, Vec2, Vec3};

pub(super) fn sconce(b: &mut Builder, base: Vec3, side: f32) {
    let brass = Paint::new(mat::COPPER, [0.42, 0.25, 0.11]).aux(0.16);
    let shade = Paint::new(mat::EMISSIVE, [1.08, 0.77, 0.42]);
    b.rounded(
        base - Vec3::new(0.037, 0.21, 0.095),
        base + Vec3::new(0.037, 0.20, 0.095),
        0.021,
        brass,
    );
    let tip = base + Vec3::new(side * 0.20, 0.04, 0.0);
    rod(b, base, tip, 0.029, brass);
    b.round(tip, 0.082, 0.063, 0.042, 20, brass);
    b.round(tip + Vec3::Y * 0.041, 0.064, 0.093, 0.164, 24, shade);
    b.round(tip + Vec3::Y * 0.202, 0.092, 0.062, 0.027, 24, brass);
}

pub(super) fn chandelier(b: &mut Builder, center: Vec3) {
    let brass = Paint::new(mat::COPPER, [0.51, 0.32, 0.14]).aux(0.17);
    b.round(
        Vec3::new(center.x, b.dimensions.y - 0.083, center.z),
        0.28,
        0.19,
        0.083,
        32,
        brass,
    );
    rod(
        b,
        center,
        Vec3::new(center.x, b.dimensions.y - 0.08, center.z),
        0.034,
        brass,
    );
    b.round(center - Vec3::Y * 0.09, 0.17, 0.10, 0.16, 28, brass);
    for index in 0..8 {
        let angle = index as f32 * std::f32::consts::TAU / 8.0;
        let out = Vec3::new(angle.cos(), 0.0, angle.sin());
        let points = [
            center + out * 0.10,
            center + out * 0.28 - Vec3::Y * 0.16,
            center + out * 0.53 - Vec3::Y * 0.19,
            center + out * 0.69 - Vec3::Y * 0.10,
            center + out * 0.72 + Vec3::Y * 0.04,
        ];
        for pair in points.windows(2) {
            rod(b, pair[0], pair[1], 0.017, brass);
        }
        let candle = points[4];
        b.round(candle, 0.055, 0.087, 0.061, 18, brass);
        b.round(
            candle + Vec3::Y * 0.061,
            0.062,
            0.111,
            0.17,
            20,
            Paint::new(mat::EMISSIVE, [0.96, 0.69, 0.44]),
        );
    }
}

pub(super) fn rod(b: &mut Builder, a: Vec3, c: Vec3, radius: f32, paint: Paint) {
    let d = c - a;
    let xf = Mat4::from_rotation_translation(
        Quat::from_rotation_arc(Vec3::Y, d.normalize()),
        b.origin + a,
    );
    b.mesh.cylinder(
        xf,
        radius,
        radius * 0.92,
        d.length() * 1.035,
        12,
        true,
        &paint,
    );
}

pub(super) fn pottery(b: &mut Builder, p: Vec3, diameter: f32, height: f32, color: [f32; 3]) {
    let clay = Paint::new(mat::TERRACOTTA, color);
    let glaze = Paint::new(mat::GLOSS_PAINT, color.map(|v| v * 1.11));
    let radius = diameter * 0.5;
    for (y, r0, r1, dy, paint) in [
        (0.00, 0.53, 0.69, 0.11, clay),
        (0.11, 0.69, 0.94, 0.31, glaze),
        (0.42, 0.94, 1.00, 0.16, glaze),
        (0.58, 1.00, 0.90, 0.18, glaze),
        (0.76, 0.90, 0.65, 0.15, glaze),
        (0.91, 0.65, 0.69, 0.09, clay),
    ] {
        b.round(
            p + Vec3::Y * y * height,
            radius * r0,
            radius * r1,
            height * dy,
            24,
            paint,
        );
    }
    b.round(
        p + Vec3::Y * (height - 0.008),
        radius * 0.56,
        radius * 0.53,
        0.009,
        24,
        stone([0.095, 0.067, 0.04]),
    );
}

pub(super) fn potted_olive(b: &mut Builder, center: Vec2, scale: f32, seed: u64) {
    let p = Vec3::new(center.x, 0.0, center.y);
    pottery(b, p, 0.58 * scale, 0.48 * scale, [0.50, 0.24, 0.13]);
    // a young tree in a pot: a grown olive made 1.3 m high, its turn and lean by the seed
    let steps = crate::trees::grow_one(["olive_a", "olive_b", "olive_c"][seed as usize % 3]);
    let foliage = &steps[steps.len().min(3) - 1].1;
    let top = foliage.vertices.iter().map(|v| v.pos[1]).fold(0.1, f32::max);
    b.mesh.append(
        foliage,
        Mat4::from_translation(b.origin + p + Vec3::Y * (0.42 * scale))
            * Mat4::from_scale(Vec3::splat(1.3 / top * scale)),
    );
    let half = Vec3::new(0.27, 0.0, 0.27) * scale;
    b.obstacle(p - half, p + half + Vec3::Y * (1.3 * scale));
}

pub(super) fn porcelain(b: &mut Builder, p: Vec3, size: f32) {
    let white = Paint::new(mat::GLOSS_PAINT, [0.81, 0.82, 0.72]);
    let navy = Paint::new(mat::GLOSS_PAINT, [0.13, 0.26, 0.37]);
    let coffee = Paint::new(mat::GLOSS_PAINT, [0.15, 0.066, 0.03]);
    b.round(p, size * 0.81, size * 0.98, 0.016, 24, white);
    b.round(
        p + Vec3::Y * 0.016,
        size * 0.41,
        size * 0.54,
        size * 0.69,
        24,
        white,
    );
    b.round(
        p + Vec3::Y * (0.018 + size * 0.69),
        size * 0.54,
        size * 0.56,
        0.012,
        24,
        navy,
    );
    b.round(
        p + Vec3::Y * (0.017 + size * 0.69),
        size * 0.49,
        size * 0.48,
        0.014,
        24,
        coffee,
    );
    let a = p + Vec3::new(size * 0.39, size * 0.46, 0.0);
    let c = p + Vec3::new(size * 0.88, size * 0.58, 0.0);
    let d = p + Vec3::new(size * 0.83, size * 0.32, 0.0);
    let e = p + Vec3::new(size * 0.43, size * 0.25, 0.0);
    for (u, v) in [(a, c), (c, d), (d, e)] {
        rod(b, u, v, 0.010, white);
    }
}

pub(super) fn espresso_machine(b: &mut Builder, p: Vec3) {
    let enamel = Paint::new(mat::GLOSS_PAINT, [0.08, 0.22, 0.18]);
    let chrome = Paint::new(mat::METAL, [0.72, 0.73, 0.69]);
    let dark = metal([0.13, 0.12, 0.10]);
    b.rounded(
        p + Vec3::new(-0.37, 0.028, -0.20),
        p + Vec3::new(0.37, 0.55, 0.23),
        0.085,
        enamel,
    );
    b.rounded(
        p + Vec3::new(-0.36, 0.005, -0.32),
        p + Vec3::new(0.36, 0.070, 0.21),
        0.028,
        chrome,
    );
    for x in [-0.18, 0.16] {
        let a = p + Vec3::new(x, 0.34, -0.22);
        b.round(a, 0.072, 0.067, 0.044, 22, chrome);
        rod(
            b,
            a - Vec3::new(0.0, 0.006, 0.03),
            a - Vec3::new(0.075, 0.011, 0.24),
            0.021,
            dark,
        );
        porcelain(b, p + Vec3::new(x, 0.075, -0.26), 0.063);
    }
    for index in 0..11 {
        let x = -0.28 + index as f32 * 0.053;
        b.rounded(
            p + Vec3::new(x, 0.067, -0.31),
            p + Vec3::new(x + 0.014, 0.074, -0.19),
            0.003,
            dark,
        );
    }
    for x in [-0.13, 0.13] {
        porcelain(b, p + Vec3::new(x, 0.553, 0.025), 0.071);
    }
    let dial = p + Vec3::new(0.23, 0.446, -0.148);
    let dial_frame = Mat4::from_rotation_translation(
        Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
        b.origin + dial,
    );
    b.mesh
        .cylinder(dial_frame, 0.058, 0.057, 0.052, 24, true, &chrome);
    b.mesh.cylinder(
        dial_frame * Mat4::from_translation(Vec3::Y * 0.051),
        0.046,
        0.045,
        0.004,
        24,
        true,
        &Paint::new(mat::GLOSS_PAINT, [0.76, 0.72, 0.58]),
    );
}

pub(super) fn ledger(b: &mut Builder, p: Vec3, scale: f32) {
    let a = p - Vec3::new(0.13 * scale, 0.0, 0.10 * scale);
    let d = p + Vec3::new(0.13 * scale, 0.0, 0.10 * scale);
    b.rounded(
        a,
        d + Vec3::Y * (0.021 * scale),
        0.007,
        Paint::new(mat::FABRIC, [0.22, 0.085, 0.064]),
    );
    b.rounded(
        a + Vec3::new(0.008, 0.020, 0.009) * scale,
        d + Vec3::new(-0.008, 0.033, -0.009) * scale,
        0.005,
        plaster([0.75, 0.69, 0.56]),
    );
    let trim = metal([0.48, 0.35, 0.16]);
    rod(
        b,
        a + Vec3::new(0.093, 0.039, 0.10) * scale,
        d + Vec3::new(-0.024, 0.039, -0.07) * scale,
        0.005 * scale,
        trim,
    );
}

pub(super) fn patterned_floor(b: &mut Builder, pitch: f32, seed: u64, tones: &[[f32; 3]]) {
    let mut rng = Rng::new(seed);
    let inset = b.dimensions.x * 0.5 - 0.25;
    let depth = b.dimensions.z - 0.25;
    let cols = (inset * 2.0 / pitch).ceil() as usize;
    let rows = (depth / pitch).ceil() as usize;
    let edge = 0.013;
    for j in 0..rows {
        for i in 0..cols {
            let tone = tones[(j + i * 2) % tones.len()].map(|v| v * rng.range(0.89, 1.075));
            let x = -inset + pitch * i as f32;
            let z = pitch * j as f32;
            let x1 = (x + pitch - edge).min(inset);
            let z1 = (z + pitch - edge).min(depth);
            if x1 <= x || z1 <= z {
                continue;
            }
            let tile = stone(tone);
            let r = 0.010;
            let outer = [
                Vec3::new(x, -0.009, z),
                Vec3::new(x, -0.009, z1),
                Vec3::new(x1, -0.009, z1),
                Vec3::new(x1, -0.009, z),
            ];
            let inner = [
                Vec3::new(x + r, 0.006, z + r),
                Vec3::new(x + r, 0.006, z1 - r),
                Vec3::new(x1 - r, 0.006, z1 - r),
                Vec3::new(x1 - r, 0.006, z + r),
            ];
            if x1 - x > r * 2.0 && z1 - z > r * 2.0 {
                b.mesh.quad_metric(inner.map(|v| b.origin + v), &tile);
                for k in 0..4 {
                    let n = (k + 1) % 4;
                    b.mesh.quad_metric(
                        [outer[k], outer[n], inner[n], inner[k]].map(|v| b.origin + v),
                        &tile,
                    );
                }
            }
            if tones.len() < 4 || (j + i) % 2 == 1 {
                continue;
            }
            let c = Vec2::new((x + x1) * 0.5, (z + z1) * 0.5);
            let d = ((x1 - x).min(z1 - z)) * 0.19;
            let decal = Paint::new(mat::GLOSS_PAINT, [0.24, 0.16, 0.085]).ao(0.94);
            for k in 0..4 {
                let t = k as f32 * std::f32::consts::FRAC_PI_2;
                let out = Vec2::new(t.cos(), t.sin());
                let rt = Vec2::new(-out.y, out.x);
                let points = [
                    c,
                    c + out * d * 0.60 + rt * d * 0.22,
                    c + out * d,
                    c + out * d * 0.60 - rt * d * 0.22,
                ];
                b.mesh.quad_metric(
                    points.map(|v| b.origin + Vec3::new(v.x, 0.007, v.y)),
                    &decal,
                );
            }
        }
    }
}

pub(super) fn terracotta_hearth(b: &mut Builder, x: f32, z: f32) {
    let coarse = Paint::new(mat::ROCK, [0.38, 0.31, 0.22]).aux(0.30);
    let soot = Paint::new(mat::CONCRETE, [0.13, 0.095, 0.066]);
    b.rounded(
        Vec3::new(x - 1.48, 0.0, z - 0.65),
        Vec3::new(x + 1.48, 0.24, z),
        0.06,
        stone([0.62, 0.53, 0.41]),
    );
    b.rounded(
        Vec3::new(x - 0.82, 0.21, z - 0.25),
        Vec3::new(x + 0.82, 1.30, z + 0.02),
        0.025,
        soot,
    );
    b.arch(x, z - 0.29, 0.79, 0.91, 0.36, 0.24);
    b.rounded(
        Vec3::new(x - 1.07, 1.51, z - 0.59),
        Vec3::new(x + 1.07, 1.69, z),
        0.048,
        wood([0.46, 0.28, 0.15]),
    );
    b.rounded(
        Vec3::new(x - 1.0, 1.70, z - 0.37),
        Vec3::new(x + 1.0, b.dimensions.y, z + 0.04),
        0.025,
        coarse,
    );
    for i in 0..8 {
        let off = (i as f32 * 1.96).cos() * 0.56;
        let y = 0.27 + (i % 3) as f32 * 0.067;
        let p = Vec3::new(x + off, y, z - 0.44);
        rod(
            b,
            p + Vec3::new(-0.22, 0.0, -0.12),
            p + Vec3::new(0.21, 0.034, 0.17),
            0.057,
            wood([0.35, 0.21, 0.11]),
        );
    }
    pottery(
        b,
        Vec3::new(x + 0.71, 1.692, z - 0.27),
        0.26,
        0.34,
        [0.28, 0.43, 0.35],
    );
    b.obstacle(
        Vec3::new(x - 1.45, 0.0, z - 0.65),
        Vec3::new(x + 1.45, 1.69, z + 0.03),
    );
}

pub(super) fn lettering(b: &mut Builder, center: Vec3, text: &str, p: f32, paint: Paint) {
    // Cut, punched letters with the squared lettering common on metal plates.
    let glyphs = |c| match c {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 17, 30, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 16, 30, 16, 16, 31],
        'F' => [31, 16, 16, 30, 16, 16, 16],
        'I' => [31, 4, 4, 4, 4, 4, 31],
        'J' => [15, 2, 2, 2, 2, 18, 12],
        'K' => [17, 18, 20, 24, 20, 18, 17],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 21, 17, 17, 17],
        'N' => [17, 25, 25, 21, 19, 19, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'P' => [30, 17, 17, 30, 16, 16, 16],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 16, 14, 1, 1, 30],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'V' => [17, 17, 17, 17, 17, 10, 4],
        'Z' => [31, 1, 2, 4, 8, 16, 31],
        _ => [0; 7],
    };
    // The sign's front faces the entrance at negative Z. Screen-right is
    // negative X as the visitor looks into the room.
    let start = center.x + (text.chars().count() as f32 * 6.0 - 1.0) * p * 0.5;
    for (i, c) in text.chars().enumerate() {
        for (j, row) in glyphs(c).into_iter().enumerate() {
            for k in 0..5 {
                if row & (1 << (4 - k)) != 0 {
                    let a = Vec3::new(
                        start - (i * 6 + k + 1) as f32 * p,
                        center.y + (3 - j as i32) as f32 * p,
                        center.z,
                    );
                    b.panel(a, a + Vec3::new(p * 1.01, p * 1.01, 0.005), paint);
                }
            }
        }
    }
}

pub(super) fn bed(b: &mut Builder, center: Vec2, size: Vec2, linen: [f32; 3]) {
    let lo = center - size * 0.5;
    let hi = center + size * 0.5;
    let oak = wood([0.35, 0.21, 0.13]);
    for x in [lo.x + 0.075, hi.x - 0.075] {
        for z in [lo.y + 0.08, hi.y - 0.08] {
            b.round(Vec3::new(x, 0.0, z), 0.043, 0.065, 0.295, 16, oak);
        }
    }
    let base = Vec3::new(lo.x, 0.24, lo.y);
    let top = Vec3::new(hi.x, 0.51, hi.y);
    b.rounded(base, top, 0.083, oak);
    b.obstacle(base, top);
    b.rounded(
        Vec3::new(lo.x + 0.03, 0.47, lo.y + 0.06),
        Vec3::new(hi.x - 0.03, 0.69, hi.y - 0.058),
        0.096,
        Paint::new(mat::FABRIC, [0.76, 0.72, 0.61]),
    );
    b.rounded(
        Vec3::new(lo.x - 0.042, 0.45, hi.y - 0.10),
        Vec3::new(hi.x + 0.042, 1.26, hi.y + 0.05),
        0.085,
        oak,
    );
    b.rounded(
        Vec3::new(lo.x + 0.04, 0.61, hi.y - 0.134),
        Vec3::new(hi.x - 0.04, 1.17, hi.y - 0.066),
        0.032,
        Paint::new(mat::FABRIC, linen.map(|x| x * 0.72)),
    );
    let width = size.x.min(1.36);
    for dx in [-0.245, 0.245] {
        let p = center.x + dx * width;
        b.rounded(
            Vec3::new(p - width * 0.205, 0.677, hi.y - 0.54),
            Vec3::new(p + width * 0.205, 0.82, hi.y - 0.16),
            0.071,
            Paint::new(mat::FABRIC, [0.85, 0.81, 0.68]),
        );
    }
    let cover = Paint::new(mat::FABRIC, linen);
    b.rounded(
        Vec3::new(lo.x + 0.043, 0.675, lo.y + 0.057),
        Vec3::new(hi.x - 0.045, 0.74, hi.y - 0.58),
        0.032,
        cover,
    );
    for x in [lo.x + 0.045, hi.x - 0.044] {
        b.rounded(
            Vec3::new(x - 0.033, 0.50, lo.y + 0.11),
            Vec3::new(x + 0.033, 0.732, hi.y - 0.57),
            0.032,
            cover,
        );
    }
    for (offset, color) in [
        (0.22, [0.71, 0.54, 0.35]),
        (0.28, linen),
        (0.32, [0.70, 0.52, 0.32]),
    ] {
        b.rounded(
            Vec3::new(lo.x + 0.043, 0.738, lo.y + offset),
            Vec3::new(hi.x - 0.045, 0.757, lo.y + offset + 0.052),
            0.009,
            Paint::new(mat::FABRIC, color),
        );
    }
}

pub(super) fn wash_stand(b: &mut Builder, p: Vec3) {
    let brass = Paint::new(mat::COPPER, [0.53, 0.36, 0.17]).aux(0.14);
    let porcelain = Paint::new(mat::GLOSS_PAINT, [0.82, 0.79, 0.69]);
    let finish = wood([0.43, 0.26, 0.13]);
    let lo = p + Vec3::new(-0.58, 0.04, -0.33);
    let hi = p + Vec3::new(0.58, 0.86, 0.32);
    b.rounded(lo, hi, 0.035, finish);
    b.obstacle(lo, hi);
    b.rounded(
        p + Vec3::new(-0.62, 0.84, -0.36),
        p + Vec3::new(0.62, 0.92, 0.36),
        0.031,
        stone([0.71, 0.66, 0.55]),
    );
    b.round(p + Vec3::Y * 0.918, 0.21, 0.309, 0.13, 32, porcelain);
    b.round(
        p + Vec3::Y * 1.043,
        0.292,
        0.30,
        0.007,
        32,
        Paint::new(mat::GLASS_DARK, [0.29, 0.32, 0.28]),
    );
    let stem = p + Vec3::new(0.0, 0.916, 0.249);
    let bend = p + Vec3::new(0.0, 1.30, 0.247);
    let outlet = p + Vec3::new(0.0, 1.225, 0.057);
    rod(b, stem, bend, 0.025, brass);
    rod(
        b,
        bend,
        bend.lerp(outlet, 0.55) + Vec3::Y * 0.024,
        0.025,
        brass,
    );
    rod(
        b,
        bend.lerp(outlet, 0.55) + Vec3::Y * 0.024,
        outlet,
        0.023,
        brass,
    );
    b.rounded(
        p + Vec3::new(-0.41, 1.20, 0.263),
        p + Vec3::new(0.41, 2.16, 0.342),
        0.039,
        brass,
    );
    b.rounded(
        p + Vec3::new(-0.38, 1.24, 0.249),
        p + Vec3::new(0.38, 2.12, 0.27),
        0.011,
        Paint::new(mat::GLASS_DARK, [0.43, 0.45, 0.42]),
    );
}
