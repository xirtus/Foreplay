// SPDX-License-Identifier: MPL-2.0
//! Root-relative plant assemblies for instancing on unconstrained maps.
//! Materials and branch-card layout are shared with the fixed courses.
use super::*;
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Form {
    Broadleaf,
    Fir,
    Palm,
    Bay,
    Fern,
    Flowers,
    Tuft,
    Sedge,
}

fn palm(f: &mut Faces, r: &mut Seed) {
    let drift = radial(r.angle()) * r.range(0.57, 1.74);
    let t = trunk::<9>(f, r, Vec3::ZERO, 5.64, drift, true);
    for i in 1..17 {
        let u = i as f32 / 17.;
        let rad = 0.22 - 0.148 * u;
        stem::<9>(
            f,
            t(u - 0.01),
            t(u + 0.01),
            rad * 1.04,
            rad,
            WOOD | 0xa97c4d,
        );
    }
    let origin = t(1.);
    let first = r.angle();
    for i in 0..17 {
        let phase = i as f32 / 17.;
        let a = first + i as f32 * GOLDEN + r.range(-0.18, 0.18);
        let dir = radial(a);
        let side = UP.cross(dir);
        let extent = r.range(2.45, 3.04) * (1. - 0.55 * phase * phase);
        let up = 1.16 + phase * 1.92;
        let fall = 2.65 - 1.19 * phase;
        let point = |p: f32| origin + dir * extent * p + UP * (up * p - fall * p * p);
        let base = if i == 0 {
            0xb78740
        } else if i < 4 {
            0x727338
        } else if i < 12 {
            0x547c3c
        } else {
            0x94a54b
        };
        for j in 0..7 {
            let a = j as f32 / 7.;
            let b = a + 1. / 7.;
            let axis = point(b) - point(a);
            let end = point(b);
            let ra = 0.028 * (1. - a);
            stem::<3>(f, point(a), end, ra, ra * 0.83, LEAF | 0x9d9c53);
            let stem = axis.normalize();
            for sign in [-1., 1.] {
                let lateral = side * sign;
                let lift = r.range(0.04, 0.14);
                for k in 0..3 {
                    let u = a + (k as f32 + 0.43) / 21.;
                    let root = point(u);
                    let width = 0.52 * (0.19 + 0.81 * (u * PI).sin()) * r.range(0.93, 1.12);
                    let tip = root + (stem * 0.51 + lateral - UP * (lift + 0.21 * u)) * width;
                    let half = stem * width * 0.136;
                    let color = tint(LEAF | base, r.range(0.81, 1.16) * (0.72 + 0.39 * u));
                    let mid = root.lerp(tip, 0.38) + UP * (width * 0.15);
                    f([root, mid - half, mid + half], color);
                    f([mid - half, mid + half, tip], tint(color, 0.92));
                }
            }
        }
    }
}

fn tuft(f: &mut Faces, r: &mut Seed, long: bool, variant: usize) {
    let hue = match variant % 3 {
        0 => 0x8d9d45,
        1 => 0x647e32,
        _ => 0xb7a455,
    };
    for i in 0..if long { 14 } else { 10 } {
        let v = radial(r.angle());
        let foot = r.offset(if long { 0.175 } else { 0.134 }) - 0.025 * UP;
        let h = if long {
            r.range(0.27, 0.65)
        } else {
            r.range(0.085, 0.26)
        };
        let w = UP.cross(v) * r.range(0.009, 0.022);
        let tip = foot + (UP * r.range(0.77, 1.) + v * r.range(0.2, 0.93)) * h;
        let color = tint(LEAF | hue, r.range(0.74, 1.22));
        if i % 3 == 0 || long {
            let mid = foot.lerp(tip, 0.59) + UP * h * 0.15;
            f([foot - w, foot + w, mid - w * 0.8], tint(color, 0.77));
            f([foot + w, mid + w * 0.8, mid - w * 0.8], tint(color, 0.83));
            f([mid - w * 0.8, mid + w * 0.8, tip], color);
            if long && i % 5 == 1 {
                f(
                    [tip - w * 0.8, tip + w * 0.8, tip + UP * 0.112],
                    FLOWER | 0xd2b975,
                );
            }
        } else {
            f([foot - w, foot + w, tip], color);
        }
    }
}

pub(crate) fn emit(form: Form, variant: usize, mut out: impl FnMut([Vec3; 3], u32)) {
    let mut seed = Seed(0xc014b212 ^ (variant as u32 + 1).wrapping_mul(0x63d83595));
    let r = &mut seed;
    let p = Vec3::ZERO;
    match form {
        Form::Broadleaf => {
            let color = [0x68863c, 0x8d9d42, 0x456b35, 0x708734][variant % 4];
            let s = vec3(3., 2.7, 2.95);
            orchard(
                &mut |pts, c| out(pts.map(|v| v * s), c),
                r,
                p,
                3.96,
                LEAF | color,
                13,
            )
        }
        Form::Fir => evergreen(&mut out, r, p, 18.4, false, true),
        Form::Palm => palm(&mut out, r),
        Form::Bay => thicket(&mut out, r, p, 0.82, variant % 3 == 2),
        Form::Fern => fern(&mut out, r, p, 0.77),
        Form::Flowers => {
            let tint = [0xffd95d, 0xb0bdf5, 0xfffaf1][variant % 3];
            for _ in 0..5 {
                let root = r.offset(0.24);
                let h = r.range(0.18, 0.43);
                bloom(&mut out, r, root, h, FLOWER | tint);
            }
        }
        Form::Tuft | Form::Sedge => tuft(&mut out, r, form == Form::Sedge, variant),
    }
}
