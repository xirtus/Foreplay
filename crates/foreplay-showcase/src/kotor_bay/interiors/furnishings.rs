//! Joinery, plaster, stone and commercial fixtures for the four room plans.

use super::{Builder, dressing, metal, plaster, stone, wood};
use crate::mesh::{Paint, Rng, mat, wall_paint};
use bevy_math::{Vec2, Vec3};
use std::f32::consts::PI;

type Spots = Vec<(Vec2, f32)>;

pub(super) fn house(b: &mut Builder) -> Spots {
    let wall = wall_paint(
        plaster([0.76, 0.68, 0.54]),
        b.origin.y,
        b.origin.y + b.dimensions.y,
    );
    b.shell(wall, stone([0.39, 0.31, 0.23]), false);
    dressing::patterned_floor(
        b,
        0.52,
        19,
        &[
            [0.64, 0.52, 0.37],
            [0.56, 0.44, 0.31],
            [0.67, 0.55, 0.37],
            [0.60, 0.49, 0.33],
        ],
    );
    b.partition(5.8, &[(0.0, 1.64)], wall, false);
    b.partition(10.18, &[(-0.58, 1.53)], wall, false);
    beams(
        b,
        &[1.6, 3.5, 5.3, 7.4, 9.3, 11.37, 13.03],
        [0.39, 0.24, 0.12],
    );
    pendant(b, -0.5, 11.81, 2.79, [0.83, 0.74, 0.52]);
    pendant(b, 0.0, 3.35, 2.78, [0.88, 0.73, 0.48]);
    pendant(b, 0.1, 8.10, 2.79, [0.87, 0.76, 0.54]);
    skirting(b, [0.40, 0.31, 0.20]);
    kitchen(b, -3.64, 4.05, 3.35);
    dressing::porcelain(b, Vec3::new(-3.30, 0.926, 4.80), 0.095);
    dressing::pottery(
        b,
        Vec3::new(-3.38, 0.925, 5.15),
        0.21,
        0.29,
        [0.62, 0.48, 0.26],
    );
    dressing::potted_olive(b, Vec2::new(2.97, 2.1), 0.89, 0x470);
    dressing::sconce(b, Vec3::new(-3.60, 1.87, 2.15), 1.0);
    dressing::sconce(b, Vec3::new(3.60, 1.82, 3.63), -1.0);
    dressing::porcelain(b, Vec3::new(1.74, 0.461, 3.25), 0.081);
    dressing::ledger(b, Vec3::new(2.0, 0.462, 3.34), 0.73);
    sofa(b, 2.50, 4.47, 1.78, [0.34, 0.28, 0.23]);
    rug(
        b,
        Vec2::new(1.71, 3.46),
        Vec2::new(2.2, 1.48),
        [0.42, 0.22, 0.16],
    );
    table(
        b,
        Vec2::new(1.82, 3.26),
        Vec2::new(0.8, 0.49),
        0.46,
        [0.44, 0.28, 0.15],
    );
    bookcase(b, -2.56, 9.8, 1.78, [0.43, 0.31, 0.21], 19);
    dressing::terracotta_hearth(b, 1.65, 10.15);
    sofa(b, 2.15, 8.84, 2.03, [0.36, 0.30, 0.28]);
    table(
        b,
        Vec2::new(1.5, 7.85),
        Vec2::new(0.92, 0.47),
        0.44,
        [0.54, 0.37, 0.22],
    );
    picture(
        b,
        Vec3::new(-1.87, 1.75, b.dimensions.z - 0.25),
        Vec2::new(0.82, 0.66),
    );
    dressing::bed(
        b,
        Vec2::new(1.84, 12.53),
        Vec2::new(1.66, 2.07),
        [0.28, 0.42, 0.35],
    );
    table(
        b,
        Vec2::new(0.58, 13.03),
        Vec2::new(0.48, 0.53),
        0.58,
        [0.42, 0.28, 0.17],
    );
    dressing::pottery(
        b,
        Vec3::new(0.54, 0.58, 13.03),
        0.164,
        0.24,
        [0.55, 0.41, 0.23],
    );
    dressing::wash_stand(b, Vec3::new(-2.31, 0.0, 13.24));
    vec![(Vec2::new(-1.56, 4.66), 1.0), (Vec2::new(-1.08, 8.05), 0.4)]
}

pub(super) fn bar(b: &mut Builder) -> Spots {
    let wall = wall_paint(
        Paint::new(mat::ASHLAR, [0.72, 0.68, 0.61]),
        b.origin.y,
        b.origin.y + b.dimensions.y,
    );
    b.shell(wall, stone([0.26, 0.24, 0.19]), false);
    dressing::patterned_floor(
        b,
        0.61,
        141,
        &[[0.48, 0.42, 0.35], [0.44, 0.37, 0.29], [0.53, 0.44, 0.35]],
    );
    for z in [1.60, 4.54, 7.84, 10.92] {
        dressing::sconce(b, Vec3::new(-5.02, 2.09, z), 1.0);
    }
    b.partition(9.4, &[(0.0, 1.8)], wall, false);
    beams(b, &[1.8, 3.9, 6.0, 8.1, 10.6, 12.7], [0.31, 0.19, 0.10]);
    for (x, z) in [(-2.75, 3.19), (-2.75, 6.48), (1.99, 6.31), (0.2, 11.4)] {
        pendant(b, x, z, 2.83, [0.92, 0.68, 0.38]);
    }
    for (i, z) in [3.24, 6.68].into_iter().enumerate() {
        let p = b.origin + Vec3::new(-2.88, 0.0, z);
        crate::town::cafe_table_at(&mut b.mesh, p, 0xada7 + i as u64, false);
        b.obstacle(
            Vec3::new(-3.71, 0.0, z - 0.82),
            Vec3::new(-2.05, 0.95, z + 0.82),
        );
    }
    counter(
        b,
        Vec2::new(2.72, 7.32),
        Vec2::new(3.52, 0.82),
        1.1,
        [0.41, 0.23, 0.10],
        [0.36, 0.28, 0.21],
    );
    let plate = Paint::new(mat::WOOD_PAINT, [0.18, 0.27, 0.21]);
    b.rounded(
        Vec3::new(0.94, 2.47, 8.57),
        Vec3::new(4.41, 2.87, 8.79),
        0.036,
        plate,
    );
    dressing::lettering(
        b,
        Vec3::new(2.69, 2.67, 8.557),
        "KONOBA",
        0.035,
        stone([0.87, 0.73, 0.48]),
    );
    shelves_with_bottles(b, 2.68, 8.84, 3.55);
    dressing::espresso_machine(b, Vec3::new(3.72, 1.10, 7.28));
    dressing::ledger(b, Vec3::new(1.45, 1.104, 7.19), 0.88);
    for (x, z, seed) in [(-2.49, 3.34, 8), (-3.06, 6.53, 17), (-2.66, 6.79, 28)] {
        dressing::porcelain(b, Vec3::new(x, 0.761, z), 0.075);
        dressing::pottery(
            b,
            Vec3::new(x - 0.27, 0.761, z + 0.055),
            0.13,
            0.14 + seed as f32 * 0.0007,
            [0.38, 0.46, 0.34],
        );
    }
    dressing::potted_olive(b, Vec2::new(4.67, 2.03), 1.03, 5269);
    bench(b, Vec2::new(-3.56, 12.53), 2.4, [0.32, 0.23, 0.16]);
    bookcase(b, 2.85, 12.7, 2.4, [0.44, 0.28, 0.15], 7);
    vec![
        (Vec2::new(1.05, 8.29), -2.7),
        (Vec2::new(2.55, 4.85), -1.3),
        (Vec2::new(-1.12, 11.45), 2.0),
    ]
}

pub(super) fn hotel(b: &mut Builder) -> Spots {
    let wall = wall_paint(
        plaster([0.77, 0.68, 0.55]),
        b.origin.y,
        b.origin.y + b.dimensions.y,
    );
    let floor = stone([0.43, 0.38, 0.31]);
    b.shell(wall, floor, false);
    b.partition(9.9, &[(0.0, 2.38)], wall, false);
    b.partition(16.18, &[(0.0, 1.95)], wall, false);
    skirting(b, [0.40, 0.29, 0.18]);
    dressing::patterned_floor(
        b,
        0.84,
        27,
        &[
            [0.72, 0.67, 0.58],
            [0.61, 0.54, 0.45],
            [0.73, 0.67, 0.58],
            [0.63, 0.55, 0.44],
        ],
    );
    dressing::chandelier(b, Vec3::new(0.0, 3.67, 4.66));
    dressing::chandelier(b, Vec3::new(0.0, 3.67, 12.30));
    dressing::potted_olive(b, Vec2::new(5.66, 2.65), 1.32, 642);
    dressing::potted_olive(b, Vec2::new(-5.42, 2.65), 1.21, 647);
    for z in [1.62, 5.4, 7.8, 11.9, 14.8] {
        dressing::sconce(b, Vec3::new(-6.1, 2.6, z), 1.0);
        dressing::sconce(b, Vec3::new(6.1, 2.6, z), -1.0);
    }
    for z in [2.12, 8.62, 14.85] {
        b.accent(
            Vec3::new(0.0, b.dimensions.y - 0.1, z),
            [0.91, 0.80, 0.59],
            0.29,
        );
    }
    counter(
        b,
        Vec2::new(3.72, 6.88),
        Vec2::new(4.2, 1.05),
        1.06,
        [0.36, 0.24, 0.13],
        [0.66, 0.62, 0.51],
    );
    bookcase(b, 3.77, 8.91, 3.35, [0.49, 0.36, 0.23], 23);
    b.rounded(
        Vec3::new(1.74, 2.44, 9.62),
        Vec3::new(5.58, 2.94, 9.85),
        0.035,
        wood([0.37, 0.23, 0.13]),
    );
    dressing::lettering(
        b,
        Vec3::new(3.65, 2.68, 9.605),
        "RECEPCIJA",
        0.033,
        stone([0.88, 0.75, 0.51]),
    );
    dressing::ledger(b, Vec3::new(3.07, 1.062, 6.84), 1.22);
    dressing::pottery(
        b,
        Vec3::new(5.42, 1.06, 6.92),
        0.32,
        0.60,
        [0.27, 0.44, 0.37],
    );
    b.round(
        Vec3::new(2.58, 1.06, 6.79),
        0.077,
        0.028,
        0.12,
        24,
        Paint::new(mat::COPPER, [0.65, 0.42, 0.14]),
    );
    sofa(b, -3.83, 6.73, 2.88, [0.46, 0.33, 0.25]);
    rug(
        b,
        Vec2::new(-3.87, 5.33),
        Vec2::new(3.75, 2.25),
        [0.33, 0.24, 0.19],
    );
    table(
        b,
        Vec2::new(-3.87, 5.06),
        Vec2::new(1.46, 0.58),
        0.43,
        [0.45, 0.31, 0.20],
    );
    picture(b, Vec3::new(-3.9, 2.38, 9.72), Vec2::new(1.28, 0.92));
    for (i, x) in [-3.3, 3.3].into_iter().enumerate() {
        let p = b.origin + Vec3::new(x, 0.0, 12.89);
        crate::town::cafe_table_at(&mut b.mesh, p, i as u64 + 1813, false);
        b.obstacle(
            Vec3::new(x - 0.91, 0.0, 12.00),
            Vec3::new(x + 0.91, 0.95, 13.78),
        );
    }
    sofa(b, -3.62, 15.43, 3.6, [0.42, 0.30, 0.26]);
    picture(b, Vec3::new(-3.64, 2.35, 16.03), Vec2::new(1.84, 0.94));
    picture(b, Vec3::new(3.64, 2.28, 16.03), Vec2::new(1.46, 0.78));
    dressing::bed(
        b,
        Vec2::new(-2.85, 20.19),
        Vec2::new(2.17, 2.35),
        [0.31, 0.29, 0.40],
    );
    rug(
        b,
        Vec2::new(-1.45, 18.86),
        Vec2::new(2.9, 1.75),
        [0.38, 0.28, 0.23],
    );
    table(
        b,
        Vec2::new(-0.91, 20.46),
        Vec2::new(0.65, 0.72),
        0.63,
        [0.50, 0.31, 0.19],
    );
    dressing::ledger(b, Vec3::new(-0.91, 0.632, 20.45), 0.77);
    dressing::wash_stand(b, Vec3::new(4.15, 0.0, 21.42));
    dressing::potted_olive(b, Vec2::new(5.34, 17.8), 1.03, 6421);
    dressing::chandelier(b, Vec3::new(0.0, 3.76, 18.67));
    vec![
        (Vec2::new(2.86, 8.02), PI),
        (Vec2::new(-1.8, 3.52), 0.5),
        (Vec2::new(1.73, 14.75), -0.4),
    ]
}

pub(super) fn mall(b: &mut Builder) -> Spots {
    let wall = stone([0.87, 0.85, 0.80]);
    b.shell(wall, stone([0.76, 0.74, 0.68]), true);
    b.partition(15.1, &[(-4.9, 4.27), (4.9, 4.27)], wall, true);
    dressing::patterned_floor(
        b,
        1.0,
        73,
        &[[0.66, 0.67, 0.64], [0.72, 0.71, 0.66], [0.60, 0.62, 0.59]],
    );
    let woodwork = wood([0.48, 0.32, 0.20]);
    let led = Paint::new(mat::EMISSIVE, [1.14, 0.93, 0.70]);
    for x in [-6.1, -1.8, 1.8, 6.1] {
        b.rounded(
            Vec3::new(x - 0.23, 5.79, 1.8),
            Vec3::new(x + 0.23, 6.13, 14.54),
            0.14,
            woodwork,
        );
        b.rounded(
            Vec3::new(x - 0.085, 5.766, 1.97),
            Vec3::new(x + 0.085, 5.823, 14.40),
            0.027,
            led,
        );
    }
    for (x, z, seed) in [
        (-4.7, 4.2, 4113),
        (4.9, 8.7, 7421),
        (-6.9, 11.7, 6128),
        (7.5, 13.8, 21),
    ] {
        dressing::potted_olive(b, Vec2::new(x, z), 1.41, seed);
    }
    let island = Vec2::new(0.27, 8.72);
    counter(
        b,
        island,
        Vec2::new(2.9, 1.36),
        1.04,
        [0.40, 0.34, 0.25],
        [0.66, 0.58, 0.49],
    );
    dressing::ledger(b, Vec3::new(0.03, 1.043, 8.58), 1.31);
    dressing::pottery(
        b,
        Vec3::new(1.27, 1.04, 8.8),
        0.38,
        0.61,
        [0.24, 0.45, 0.42],
    );
    let column = stone([0.68, 0.66, 0.61]);
    for z in [4.45, 9.63, 13.25] {
        for x in [-7.9, 7.9] {
            b.round(Vec3::new(x, 0.0, z), 0.34, 0.28, 0.29, 20, column);
            b.round(Vec3::new(x, 0.27, z), 0.28, 0.28, 5.3, 20, column);
            b.round(Vec3::new(x, 5.54, z), 0.28, 0.38, 0.43, 20, column);
            b.obstacle(
                Vec3::new(x - 0.34, 0.0, z - 0.34),
                Vec3::new(x + 0.34, 5.97, z + 0.34),
            );
        }
    }
    for z in [3.9, 7.6, 11.3, 16.3, 19.1, 21.9] {
        for x in [-5.0, 0.0, 5.0] {
            b.accent(Vec3::new(x, 6.17, z), [0.88, 0.86, 0.75], 0.27);
        }
    }
    for &(x, z) in &[(-3.1, 7.66), (3.1, 10.69)] {
        bench(b, Vec2::new(x, z), 2.06, [0.61, 0.43, 0.25]);
    }
    for x in [-4.9, 4.9] {
        storefront_header(b, x, 14.86, 4.15, if x < 0.0 { "KNJIZARA" } else { "KAFE" });
        if x < 0.0 {
            bookcase(b, x, 22.18, 6.42, [0.52, 0.43, 0.30], 29);
            table(
                b,
                Vec2::new(x - 1.74, 17.75),
                Vec2::new(1.2, 0.73),
                0.74,
                [0.53, 0.40, 0.27],
            );
            dressing::ledger(b, Vec3::new(x - 1.83, 0.746, 17.81), 1.49);
            dressing::ledger(b, Vec3::new(x - 1.54, 0.746, 17.61), 1.07);
            counter(
                b,
                Vec2::new(x + 1.1, 19.22),
                Vec2::new(2.52, 0.82),
                0.94,
                [0.42, 0.36, 0.29],
                [0.85, 0.82, 0.74],
            );
        } else {
            shelves_with_bottles(b, x + 0.47, 22.2, 4.53);
            counter(
                b,
                Vec2::new(x + 0.75, 20.22),
                Vec2::new(3.38, 0.94),
                1.08,
                [0.30, 0.39, 0.34],
                [0.79, 0.74, 0.64],
            );
            dressing::espresso_machine(b, Vec3::new(x + 1.68, 1.081, 20.19));
            let z = 17.62;
            crate::town::cafe_table_at(
                &mut b.mesh,
                b.origin + Vec3::new(x + 2.35, 0.0, z),
                26032,
                false,
            );
            b.obstacle(
                Vec3::new(x + 1.48, 0.0, z - 0.86),
                Vec3::new(x + 3.22, 0.92, z + 0.86),
            );
            dressing::porcelain(b, Vec3::new(x + 2.36, 0.761, z + 0.06), 0.086);
        }
    }
    b.solid(
        Vec3::new(-0.12, 0.0, 15.21),
        Vec3::new(0.12, 6.4, 22.98),
        wall,
    );
    vec![
        (Vec2::new(-1.9, 6.7), -0.85),
        (Vec2::new(4.4, 12.05), 0.25),
        (Vec2::new(4.9, 20.2), PI),
    ]
}

fn skirting(b: &mut Builder, tone: [f32; 3]) {
    let x = b.dimensions.x * 0.5 - 0.24;
    let z = b.dimensions.z - 0.24;
    let p = wood(tone);
    for (lo, hi) in [(-x, -x + 0.035), (x - 0.035, x)] {
        b.panel(Vec3::new(lo, 0.02, 0.24), Vec3::new(hi, 0.20, z), p);
    }
    b.panel(Vec3::new(-x, 0.02, z - 0.035), Vec3::new(x, 0.20, z), p);
}

fn beams(b: &mut Builder, rows: &[f32], tone: [f32; 3]) {
    let x = b.dimensions.x * 0.5;
    let y = b.dimensions.y;
    let material = wood(tone);
    for &z in rows {
        b.panel(
            Vec3::new(-x, y - 0.19, z - 0.09),
            Vec3::new(x, y + 0.04, z + 0.09),
            material,
        );
        b.panel(
            Vec3::new(-x, y - 0.215, z - 0.068),
            Vec3::new(x, y - 0.19, z + 0.068),
            material,
        );
    }
}

fn pendant(b: &mut Builder, x: f32, z: f32, height: f32, color: [f32; 3]) {
    b.round(
        Vec3::new(x, height, z),
        0.024,
        0.021,
        b.dimensions.y - height,
        10,
        metal([0.15, 0.12, 0.08]),
    );
    b.round(
        Vec3::new(x, height - 0.17, z),
        0.26,
        0.09,
        0.18,
        18,
        metal([0.29, 0.23, 0.12]),
    );
    b.accent(Vec3::new(x, height - 0.177, z), color, 0.22);
}

fn rug(b: &mut Builder, center: Vec2, dimensions: Vec2, color: [f32; 3]) {
    let lo = center - dimensions * 0.5;
    let hi = center + dimensions * 0.5;
    let edge = Paint::new(mat::FABRIC, [0.18, 0.10, 0.075]);
    let field = Paint::new(mat::FABRIC, color);
    b.rounded(
        Vec3::new(lo.x, 0.007, lo.y),
        Vec3::new(hi.x, 0.025, hi.y),
        0.008,
        edge,
    );
    b.panel(
        Vec3::new(lo.x + 0.075, 0.023, lo.y + 0.075),
        Vec3::new(hi.x - 0.075, 0.026, hi.y - 0.075),
        field,
    );
    let tan = Paint::new(mat::FABRIC, [0.60, 0.45, 0.29]);
    let faded = Paint::new(mat::FABRIC, [0.34, 0.44, 0.34]);
    let draw_diamond = |builder: &mut Builder, p: Vec2, w: f32, h: f32, y: f32, paint: &Paint| {
        builder.mesh.quad_metric(
            [
                p - Vec2::X * w,
                p + Vec2::Y * h,
                p + Vec2::X * w,
                p - Vec2::Y * h,
            ]
            .map(|v| builder.origin + Vec3::new(v.x, y, v.y)),
            paint,
        );
    };
    for k in -1..=1 {
        let p = center + Vec2::X * k as f32 * dimensions.x * 0.25;
        draw_diamond(b, p, dimensions.x * 0.106, dimensions.y * 0.32, 0.027, &tan);
        draw_diamond(
            b,
            p,
            dimensions.x * 0.083,
            dimensions.y * 0.26,
            0.028,
            &edge,
        );
        draw_diamond(
            b,
            p,
            dimensions.x * 0.052,
            dimensions.y * 0.15,
            0.029,
            &faded,
        );
        draw_diamond(
            b,
            p,
            dimensions.x * 0.025,
            dimensions.y * 0.087,
            0.031,
            &tan,
        );
    }
    for z in [lo.y + 0.135, hi.y - 0.135] {
        b.panel(
            Vec3::new(lo.x + 0.14, 0.027, z),
            Vec3::new(hi.x - 0.14, 0.031, z + 0.027),
            tan,
        );
    }
    let mut rng = Rng::new(7);
    let count = (dimensions.x / 0.032) as usize;
    for side in [lo.y, hi.y] {
        for i in 1..count {
            let x = lo.x + dimensions.x * i as f32 / count as f32;
            let length = rng.range(0.021, 0.055) * if side == lo.y { -1.0 } else { 1.0 };
            b.mesh.quad_metric(
                [
                    Vec3::new(x - 0.007, 0.021, side),
                    Vec3::new(x - 0.005, 0.017, side + length),
                    Vec3::new(x + 0.006, 0.017, side + length),
                    Vec3::new(x + 0.007, 0.021, side),
                ]
                .map(|v| b.origin + v),
                &tan,
            );
        }
    }
    b.rugs.push((lo, hi));
}

fn table(b: &mut Builder, center: Vec2, size: Vec2, h: f32, tone: [f32; 3]) {
    let lo = center - size * 0.5;
    let hi = center + size * 0.5;
    let timber = wood(tone);
    for x in [lo.x + 0.09, hi.x - 0.09] {
        for z in [lo.y + 0.09, hi.y - 0.09] {
            b.round(Vec3::new(x, 0.0, z), 0.034, 0.043, h - 0.04, 8, timber);
        }
    }
    let a = Vec3::new(lo.x, h - 0.046, lo.y);
    let c = Vec3::new(hi.x, h, hi.y);
    b.rounded(a, c, 0.021, timber);
    b.obstacle(a, c);
    b.panel(
        Vec3::new(lo.x + 0.035, h - 0.105, lo.y + 0.035),
        Vec3::new(hi.x - 0.035, h - 0.045, hi.y - 0.035),
        timber,
    );
}

fn bench(b: &mut Builder, center: Vec2, width: f32, tone: [f32; 3]) {
    let lo = center - Vec2::new(width * 0.5, 0.25);
    let hi = center + Vec2::new(width * 0.5, 0.25);
    let board = wood(tone);
    let foot = metal([0.22, 0.19, 0.15]);
    for x in [lo.x + 0.115, hi.x - 0.175] {
        b.solid(
            Vec3::new(x, 0.0, lo.y + 0.05),
            Vec3::new(x + 0.06, 0.46, hi.y - 0.05),
            foot,
        );
    }
    for i in 0..5 {
        let z = lo.y + i as f32 * 0.10;
        b.solid(
            Vec3::new(lo.x, 0.42, z),
            Vec3::new(hi.x, 0.48, z + 0.089),
            board,
        );
    }
}

fn sofa(b: &mut Builder, x: f32, z: f32, width: f32, cloth: [f32; 3]) {
    let l = x - width * 0.5;
    let r = x + width * 0.5;
    let p = Paint::new(mat::FABRIC, cloth);
    let seam = Paint::new(mat::FABRIC, cloth.map(|v| v * 0.80));
    let timber = wood([0.37, 0.26, 0.17]);
    for a in [l + 0.1, r - 0.10] {
        for d in [z - 0.32, z + 0.29] {
            b.round(Vec3::new(a, 0.0, d), 0.04, 0.065, 0.18, 10, timber);
        }
    }
    let base = Vec3::new(l, 0.16, z - 0.37);
    let top = Vec3::new(r, 0.42, z + 0.39);
    b.rounded(base, top, 0.092, seam);
    b.obstacle(base, top);
    let base = Vec3::new(l + 0.12, 0.40, z + 0.19);
    let top = Vec3::new(r - 0.12, 0.98, z + 0.45);
    b.rounded(base, top, 0.092, p);
    b.obstacle(base, top);
    let piping = Paint::new(mat::FABRIC, cloth.map(|v| v * 1.38));
    let pillow = Paint::new(mat::FABRIC, [0.48, 0.33, 0.18]);
    for x in [l + 0.29, r - 0.52] {
        b.rounded(
            Vec3::new(x, 0.55, z + 0.030),
            Vec3::new(x + 0.28, 0.86, z + 0.19),
            0.068,
            pillow,
        );
        b.rounded(
            Vec3::new(x + 0.135, 0.57, z + 0.022),
            Vec3::new(x + 0.151, 0.84, z + 0.038),
            0.008,
            piping,
        );
    }
    for (a, c) in [(l, l + 0.14), (r - 0.14, r)] {
        let base = Vec3::new(a, 0.39, z - 0.40);
        let top = Vec3::new(c, 0.68, z + 0.40);
        b.rounded(base, top, 0.067, p);
        b.obstacle(base, top);
    }
    let span = (width - 0.31) / 3.0;
    for k in 0..3 {
        let a = l + 0.15 + k as f32 * span;
        b.rounded(
            Vec3::new(a, 0.408, z - 0.39),
            Vec3::new(a + span - 0.014, 0.54, z + 0.19),
            0.055,
            p,
        );
        b.rounded(
            Vec3::new(a + 0.015, 0.481, z - 0.396),
            Vec3::new(a + span - 0.029, 0.490, z - 0.384),
            0.005,
            piping,
        );
        b.rounded(
            Vec3::new(a + 0.012, 0.53, z + 0.112),
            Vec3::new(a + span - 0.029, 0.94, z + 0.224),
            0.050,
            p,
        );
    }
}

fn counter(
    b: &mut Builder,
    center: Vec2,
    size: Vec2,
    height: f32,
    timber: [f32; 3],
    top: [f32; 3],
) {
    let lo = center - size * 0.5;
    let hi = center + size * 0.5;
    let wood = wood(timber);
    b.solid(
        Vec3::new(lo.x, 0.0, lo.y + 0.055),
        Vec3::new(hi.x, height - 0.041, hi.y),
        wood,
    );
    b.panel(
        Vec3::new(lo.x - 0.055, height - 0.05, lo.y - 0.036),
        Vec3::new(hi.x + 0.055, height, hi.y + 0.037),
        stone(top),
    );
    let feet = metal([0.27, 0.20, 0.12]);
    b.panel(
        Vec3::new(lo.x, 0.018, lo.y + 0.018),
        Vec3::new(hi.x, 0.10, lo.y + 0.054),
        feet,
    );
    let strips = (size.x / 0.17).round() as usize;
    for i in 0..=strips {
        let x = lo.x + i as f32 * size.x / strips as f32;
        b.panel(
            Vec3::new(x - 0.012, 0.10, lo.y + 0.027),
            Vec3::new(x + 0.012, height - 0.052, lo.y + 0.060),
            wood,
        );
    }
}

fn kitchen(b: &mut Builder, left: f32, z: f32, length: f32) {
    let (start, end) = (z - length * 0.5, z + length * 0.5);
    let worktop = stone([0.59, 0.52, 0.42]);
    let oak = wood([0.47, 0.32, 0.17]);
    let hardware = metal([0.36, 0.32, 0.24]);
    let front = left + 0.61;
    b.solid(
        Vec3::new(left, 0.0, start),
        Vec3::new(front, 0.88, end),
        oak,
    );
    b.panel(
        Vec3::new(left - 0.011, 0.873, start - 0.025),
        Vec3::new(front + 0.042, 0.925, end + 0.025),
        worktop,
    );
    for i in 0..5 {
        let a = start + i as f32 * length * 0.2;
        let c = a + length * 0.2;
        b.panel(
            Vec3::new(front, 0.12, a + 0.019),
            Vec3::new(front + 0.035, 0.836, c - 0.019),
            oak,
        );
        b.panel(
            Vec3::new(front + 0.035, 0.758, a + 0.15),
            Vec3::new(front + 0.079, 0.785, c - 0.15),
            hardware,
        );
    }
    let sink = z - 0.38;
    b.panel(
        Vec3::new(left + 0.15, 0.925, sink - 0.28),
        Vec3::new(front + 0.013, 0.944, sink + 0.28),
        hardware,
    );
    b.panel(
        Vec3::new(left + 0.205, 0.945, sink - 0.21),
        Vec3::new(front - 0.04, 0.949, sink + 0.22),
        metal([0.14, 0.13, 0.12]),
    );
    b.round(
        Vec3::new(left + 0.13, 0.925, sink),
        0.03,
        0.03,
        0.18,
        12,
        hardware,
    );
    b.panel(
        Vec3::new(left + 0.13, 1.098, sink - 0.025),
        Vec3::new(left + 0.31, 1.129, sink + 0.025),
        hardware,
    );
}

fn shelves_with_bottles(b: &mut Builder, x: f32, z: f32, width: f32) {
    let left = x - width * 0.5;
    let right = x + width * 0.5;
    let timber = wood([0.44, 0.30, 0.16]);
    let mut rng = Rng::new(0x405b);
    b.solid(
        Vec3::new(left, 0.0, z - 0.20),
        Vec3::new(right, 2.60, z),
        timber,
    );
    for y in [0.91, 1.42, 1.90, 2.31] {
        b.panel(
            Vec3::new(left, y - 0.062, z - 0.42),
            Vec3::new(right, y, z - 0.14),
            timber,
        );
        for i in 0..13 {
            if rng.f() < 0.17 {
                continue;
            }
            let x = left + 0.14 + i as f32 * (width - 0.29) / 13.0;
            let center = Vec3::new(x, y, z - rng.range(0.27, 0.34));
            bottle(b, center, rng.range(0.72, 1.12), rng.next_u64());
        }
    }
}

fn bottle(b: &mut Builder, center: Vec3, scale: f32, seed: u64) {
    let mut rng = Rng::new(seed);
    let body = Paint::new(
        mat::GLOSS_PAINT,
        *rng.pick(&[[0.07, 0.12, 0.05], [0.21, 0.10, 0.03], [0.10, 0.15, 0.15]]),
    );
    let cap = metal([0.48, 0.37, 0.16]);
    let wrap = Paint::new(mat::FABRIC, [0.80, 0.72, 0.53]);
    let r = 0.044 * scale;
    b.round(center, r * 0.94, r, 0.016 * scale, 12, body);
    b.round(
        center + Vec3::Y * 0.014 * scale,
        r,
        r,
        0.14 * scale,
        12,
        body,
    );
    b.round(
        center + Vec3::Y * 0.15 * scale,
        r,
        r * 0.45,
        0.043 * scale,
        12,
        body,
    );
    b.round(
        center + Vec3::Y * 0.192 * scale,
        r * 0.45,
        r * 0.45,
        0.043 * scale,
        12,
        body,
    );
    b.round(
        center + Vec3::Y * 0.235 * scale,
        r * 0.50,
        r * 0.51,
        0.022 * scale,
        12,
        cap,
    );
    b.round(
        center + Vec3::Y * 0.047 * scale,
        r + 0.002,
        r + 0.002,
        0.07 * scale,
        12,
        wrap,
    );
}

fn bookcase(b: &mut Builder, x: f32, z: f32, width: f32, tone: [f32; 3], seed: u64) {
    let left = x - width * 0.5;
    let right = x + width * 0.5;
    let timber = wood(tone);
    b.obstacle(
        Vec3::new(left, 0.0, z - 0.29),
        Vec3::new(right, 2.21, z + 0.08),
    );
    b.panel(
        Vec3::new(left, 0.0, z),
        Vec3::new(right, 2.21, z + 0.08),
        timber,
    );
    for x in [left, right - 0.047] {
        b.panel(
            Vec3::new(x, 0.0, z - 0.29),
            Vec3::new(x + 0.047, 2.21, z + 0.08),
            timber,
        );
    }
    let mut rng = Rng::new(seed);
    for h in [0.16, 0.60, 1.05, 1.50, 1.92, 2.20] {
        b.panel(
            Vec3::new(left, h - 0.040, z - 0.29),
            Vec3::new(right, h, z + 0.05),
            timber,
        );
        if h > 2.0 {
            continue;
        }
        let mut x = left + 0.065;
        while x < right - 0.20 {
            let w = rng.range(0.055, 0.15);
            if rng.f() > 0.30 {
                let height = rng.range(0.108, 0.29);
                let tone = *rng.pick(&[
                    [0.34, 0.16, 0.13],
                    [0.62, 0.50, 0.34],
                    [0.23, 0.27, 0.22],
                    [0.26, 0.27, 0.34],
                ]);
                let cover = Paint::new(mat::FABRIC, tone);
                let paper = plaster([0.73, 0.69, 0.60]);
                let a = z - rng.range(0.22, 0.254);
                b.panel(
                    Vec3::new(x, h, a),
                    Vec3::new(x + w, h + height, z - 0.02),
                    cover,
                );
                b.panel(
                    Vec3::new(x + 0.01, h + height, a + 0.006),
                    Vec3::new(x + w - 0.012, h + height + 0.008, z - 0.028),
                    paper,
                );
            }
            x += w + 0.017;
        }
    }
}

fn picture(b: &mut Builder, center: Vec3, dimensions: Vec2) {
    let a = center - Vec3::new(dimensions.x * 0.5, dimensions.y * 0.5, 0.039);
    let c = center + Vec3::new(dimensions.x * 0.5, dimensions.y * 0.5, 0.017);
    b.panel(a, c, wood([0.33, 0.24, 0.16]));
    let field = Paint::new(mat::FABRIC, [0.59, 0.61, 0.56]);
    b.panel(
        Vec3::new(a.x + 0.037, a.y + 0.043, a.z - 0.008),
        Vec3::new(c.x - 0.036, c.y - 0.042, a.z),
        field,
    );
    for i in 0..6 {
        let t = i as f32 / 6.0;
        let height = (dimensions.y * (0.12 + t * 0.081)).min(dimensions.y * 0.63);
        let color = [0.27 + 0.12 * t, 0.31 + 0.08 * t, 0.26 + 0.06 * t];
        let y = a.y + 0.052 + t * dimensions.y * 0.4;
        b.panel(
            Vec3::new(a.x + 0.068 + t * 0.04, y, a.z - 0.014 - t * 0.004),
            Vec3::new(
                c.x - 0.07 - t * 0.16,
                y + height * 0.18,
                a.z - 0.013 - t * 0.004,
            ),
            Paint::new(mat::FABRIC, color),
        );
    }
}

fn storefront_header(b: &mut Builder, x: f32, z: f32, width: f32, title: &str) {
    let lo = x - width * 0.5;
    let hi = x + width * 0.5;
    let aluminum = metal([0.22, 0.23, 0.21]);
    let frosted = Paint::new(mat::GLASS_DARK, [0.57, 0.62, 0.57]);
    b.panel(
        Vec3::new(lo, 2.72, z - 0.052),
        Vec3::new(hi, 3.2, z + 0.052),
        aluminum,
    );
    b.panel(
        Vec3::new(lo + 0.11, 2.78, z - 0.060),
        Vec3::new(hi - 0.11, 3.13, z - 0.051),
        frosted,
    );
    dressing::lettering(
        b,
        Vec3::new(x, 2.94, z - 0.067),
        title,
        0.035,
        Paint::new(mat::EMISSIVE, [1.23, 0.92, 0.51]),
    );
}
