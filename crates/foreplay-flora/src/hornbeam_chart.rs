// SPDX-License-Identifier: MPL-2.0
//! Reference-derived intrinsic coordinates for European hornbeam blades.

use std::fmt::Write;

// Half-width fractions measured on four leaves of MW0312069, a ruler-
// registered specimen in the Moscow Digital Herbarium (CC BY 4.0).
// Missing sections under mounting tape or another leaf were interpolated.
// See docs/houdini-foliage-architecture.md for calibration and attribution.
const STATIONS: [f32; 9] = [0.0, 0.11, 0.23, 0.37, 0.51, 0.64, 0.77, 0.89, 1.0];
const LEFT: [[f32; 9]; 4] = [
    [0., 0.521, 0.760, 0.900, 0.933, 0.848, 0.661, 0.261, 0.],
    [0., 0.556, 0.822, 1.033, 1.013, 0.908, 0.658, 0.204, 0.],
    [0., 0.665, 0.959, 0.860, 0.871, 0.733, 0.562, 0.176, 0.],
    [0., 0.928, 1.177, 1.200, 1.149, 1.174, 0.868, 0.431, 0.],
];
const RIGHT: [[f32; 9]; 4] = [
    [0., 0.605, 0.936, 1.042, 1.067, 0.958, 0.703, 0.297, 0.],
    [0., 0.546, 0.770, 0.895, 0.987, 0.868, 0.618, 0.243, 0.],
    [0., 0.793, 0.997, 1.118, 1.129, 1.003, 0.865, 0.463, 0.],
    [0., 0.840, 0.823, 0.987, 0.851, 0.766, 0.567, 0.199, 0.],
];
const ASPECT: [f32; 4] = [0.490, 0.451, 0.539, 0.523];

// Basal vein origin, end of visible midrib stations, left/right rise to
// the edge. Each curve ends at the corresponding primary marginal tooth.
const VEINS: [[f32; 4]; 4] = [
    [0.072, 0.857, 0.173, 0.166],
    [0.087, 0.853, 0.180, 0.165],
    [0.061, 0.817, 0.205, 0.180],
    [0.081, 0.845, 0.166, 0.185],
];

pub(super) fn aspect(profile: usize) -> f32 {
    ASPECT[profile]
}

pub(super) fn half_width(profile: usize, u: f32, t: f32) -> f32 {
    let widths = if u < 0.0 {
        LEFT[profile]
    } else {
        RIGHT[profile]
    };
    let i = STATIONS
        .partition_point(|&s| s < t)
        .clamp(1, STATIONS.len() - 1)
        - 1;
    let span = STATIONS[i + 1] - STATIONS[i];
    let f = ((t - STATIONS[i]) / span).clamp(0.0, 1.0);
    let slope = |j: usize| (widths[j + 1] - widths[j]) / (STATIONS[j + 1] - STATIONS[j]);
    let derivative = |j: usize| {
        if j == 0 {
            return slope(0);
        }
        if j == STATIONS.len() - 1 {
            return slope(j - 1);
        }
        let a = slope(j - 1);
        let b = slope(j);
        if a * b <= 0.0 {
            0.0
        } else {
            (2.0 * a * b) / (a + b)
        }
    };
    let a = widths[i];
    let b = widths[i + 1];
    let m0 = derivative(i) * span;
    let m1 = derivative(i + 1) * span;
    (a + f * (m0 + f * (3.0 * (b - a) - 2.0 * m0 - m1 + f * (2.0 * (a - b) + m0 + m1)))).max(0.0)
}

pub(super) fn vein_phase(profile: usize, u: f32, t: f32, pairs: u8) -> f32 {
    let [start, stop, left, right] = VEINS[profile];
    let rise = if u < 0.0 { left } else { right };
    let across = u.abs();
    let position = t - rise * across * (0.68 + 0.32 * across) * (1.15 - 0.62 * t);
    (position - start) / (stop - start) * (f32::from(pairs) - 1.0)
}

/// Primary teeth at integer phase. Secondary teeth use the same interval grid.
pub(super) fn edge_relief(phase: f32) -> f32 {
    if phase < -0.44 {
        return 0.0;
    }
    let minor = (1.0 - ((phase * 2.0 + 0.35).rem_euclid(1.0) - 0.5).abs() * 2.0).powi(3);
    let major = (1.0 - (phase - phase.round()).abs() * 2.0).powi(2);
    0.78 * major + 0.22 * minor
}

/// Emit the chart equations beside the reference coefficients. Rainline's
/// color, coverage, wind and shadow passes all evaluate this same chart.
#[must_use]
pub(super) fn wgsl() -> String {
    let mut code = String::from("const hornbeam_profile_veins = array<vec4<f32>,4>(\n");
    for [start, stop, left, right] in VEINS {
        writeln!(code, "    vec4({start:.4},{stop:.4},{left:.4},{right:.4}),").unwrap();
    }
    code.push_str(");\n");
    code.push_str(
        r#"
fn leaf_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2(uv.x - 2.0*floor(uv.x*0.5),uv.y);
}
fn leaf_phase(uv: vec2<f32>, pairs: f32) -> f32 {
    let p = hornbeam_profile_veins[min(u32(uv.x*0.5),3u)];
    let u = 2.0*leaf_uv(uv).x-1.0;
    let across = abs(u);
    let rise = select(p.w,p.z,u<0.0);
    let position = uv.y-rise*across*(0.68+0.32*across)*(1.15-0.62*uv.y);
    return (position-p.x)/(p.y-p.x)*(pairs-1.0);
}
fn leaf_edge_relief(phase: f32) -> f32 {
    let major = 1.0-2.0*abs(phase-round(phase));
    let minor = 1.0-2.0*abs(fract(phase*2.0+0.35)-0.5);
    return select(0.0,0.78*major*major+0.22*minor*minor*minor,phase>=-0.44);
}
"#,
    );
    code
}
