// SPDX-License-Identifier: MPL-2.0
//! Resample the crossing's triangle surface onto Powder's two-centimetre field.
use super::*;
use foreplay_snow::util::{fbm2, smooth};

fn axes(mesh: &Mesh) -> Result<(Vec<f32>, Vec<f32>), String> {
    let p = &mesh.pos;
    let invalid = || "Invalid crossing terrain grid".to_string();
    if !(12..=3_000_000).contains(&p.len())
        || p.len() % 3 != 0
        || p.iter().any(|v| !v.is_finite() || v.abs() > 10_000.)
    {
        return Err(invalid());
    }
    let w = p.chunks_exact(3).take_while(|v| v[2] == p[2]).count();
    if w < 2 || w == p.len() / 3 || p.len() % (3 * w) != 0 {
        return Err(invalid());
    }
    let xs: Vec<_> = p[..3 * w].chunks_exact(3).map(|v| v[0]).collect();
    let zs: Vec<_> = p.chunks_exact(3 * w).map(|row| row[2]).collect();
    if xs.windows(2).chain(zs.windows(2)).any(|q| q[0] >= q[1])
        || mesh.tri.len() != 6 * (w - 1) * (zs.len() - 1)
    {
        return Err(invalid());
    }
    for (k, v) in p.chunks_exact(3).enumerate() {
        if v[0] != xs[k % w] || v[2] != zs[k / w] {
            return Err(invalid());
        }
        if k >= w && k % w != 0 {
            let t = 6 * ((k / w - 1) * (w - 1) + k % w - 1);
            if mesh.tri[t..t + 6] != [k - w - 1, k - 1, k, k - w - 1, k, k - w] {
                return Err(invalid());
            }
        }
    }
    Ok((xs, zs))
}

fn interval(axis: &[f32], x: f32) -> (usize, f32) {
    let i = axis.partition_point(|&a| a <= x).clamp(1, axis.len() - 1) - 1;
    (i, ((x - axis[i]) / (axis[i + 1] - axis[i])).clamp(0., 1.))
}

// Same diagonal as Bank::landscape, including the near-vertical stair risers.
#[inline]
fn triangle(a: f32, b: f32, c: f32, d: f32, u: f32, v: f32) -> f32 {
    if v >= u {
        a + (c - a) * v + (d - c) * u
    } else {
        a + (b - a) * u + (d - b) * v
    }
}

fn depth(z: f32) -> f32 {
    // Keep in sync with examples/winter/bank.rs.
    let ramp = |x: f32| x.clamp(0., 1.);
    0.055 * ramp((z - 2.4) * 3.) * ramp(10.5 - z) + 0.28 * ramp((z - 4.4) * 0.8) * ramp(10.4 - z)
}

pub(super) fn field(r: &Record) -> Result<foreplay_snow::Snow, String> {
    let (xs, zs) = axes(&r.terrain)?;
    let w = xs.len();
    let p = &r.terrain.pos;
    let depths = &r.terrain.snow_depth;
    if !depths.is_empty()
        && (depths.len() != p.len() / 3 || depths.iter().any(|x| !x.is_finite() || *x < 0.))
    {
        return Err("Invalid exported snow depth".into());
    }
    let mut snow = foreplay_snow::Snow::new(foreplay_snow::Detail::BROWSER);
    snow.set_temp(-3.);
    let f = &mut snow.f;
    let fresh = foreplay_snow::field::props(f.temp).fresh_rho;
    let g = f.g;
    let at = |i: usize| i as f32 * g.cell - g.half;
    let cols: Vec<_> = (0..g.gn)
        .map(|i| {
            let x = at(i);
            let side = ((x.abs() - 1.5) * 0.6).clamp(0., 1.);
            (interval(&xs, x), side, smooth(16., 20.4, x.abs()))
        })
        .collect();
    // Evaluate wind scour on the coarse mesh, then interpolate with the bed.
    let drift: Vec<_> = p
        .chunks_exact(3)
        .map(|v| {
            0.065 * fbm2(v[0] * 0.36, v[2] * 0.15, 3) + 0.015 * fbm2(v[0] * 0.8, v[2] * 1.3, 2)
        })
        .collect();
    for j in 0..g.gn {
        let z = at(j) + 10.;
        let (row, v) = interval(&zs, z);
        let skirt = smooth(19., 20.4, -at(j));
        let (cover, density) = if (10.6..12.8).contains(&z) {
            (0.025, 890.)
        } else if (12.8..13.4).contains(&z) {
            (0.018, 440.)
        } else {
            (depth(z), fresh)
        };
        for (i, &((col, u), side, edge)) in cols.iter().enumerate() {
            let k = row * w + col;
            let y = |n: usize| p[3 * n + 1];
            let top = triangle(y(k), y(k + 1), y(k + w), y(k + w + 1), u, v);
            let wind = triangle(drift[k], drift[k + 1], drift[k + w], drift[k + w + 1], u, v);
            let blend = edge.max(skirt);
            let lane = 1. - side;
            let deck = if z < 2.4 { 0.02 * lane } else { 0. };
            // Older recordings carry only the top, so recover their buried bed
            // from the original lane profile and midpoint sunlight.
            // The exported step profile runs across the whole width. Preserve
            // the walking surface and let untouched snow bury off-path risers.
            let step = ((2.4 - z) / 0.44).clamp(0., 4.);
            let bury = (step.ceil() - step) * 0.125 * side;
            let height = top - deck - bury + side * wind * smooth(0., 0.15, top);
            let height = height + (0.4 + wind - height) * blend;
            let powder = if depths.is_empty() {
                depth(z) + side * 0.235
            } else {
                triangle(
                    depths[k],
                    depths[k + 1],
                    depths[k + w],
                    depths[k + w + 1],
                    u,
                    v,
                )
            };
            let ice = if z >= 10.6 { cover * lane } else { 0. };
            let h = (powder + ice + side * wind).max(0.) * smooth(0., 0.1, height);
            let n = j * g.gn + i;
            f.ground[n] = height - h;
            f.h[n] = h;
            f.rho[n] = fresh + (density - fresh) * lane;
        }
    }
    f.dirty.fill(3);
    snow.start_mass = f.mass();
    Ok(snow)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn diagonal_and_nonuniform_steps() {
        assert_eq!(triangle(0., 0., 0., 1., 0.25, 0.75), 0.25);
        assert_eq!(triangle(0., 0., 0., 1., 0.75, 0.25), 0.25);
        let (i, t) = interval(&[1., 2.399, 2.401, 3.], 2.4);
        assert_eq!(i, 1);
        assert!((t - 0.5).abs() < 0.001);
        assert!((depth(6.) - 0.335).abs() < 1e-6);
        assert_eq!(depth(11.), 0.);
    }
    #[test]
    fn validates_grid_before_sampling() {
        let mut mesh = Mesh {
            pos: vec![0., 0., 0., 1., 0., 0., 0., 0., 1., 1., 0., 1.],
            tri: vec![0, 2, 3, 0, 3, 1],
            rgb: vec![],
            group: vec![],
            snow_depth: vec![],
            plants: vec![],
            cabin: [0.; 3],
            branch: [0.; 3],
        };
        assert!(axes(&mesh).is_ok());
        mesh.tri[0] = usize::MAX;
        assert!(axes(&mesh).is_err());
        mesh.tri[0] = 0;
        mesh.pos[1] = f32::NAN;
        assert!(axes(&mesh).is_err());
        mesh.pos.clear();
        assert!(axes(&mesh).is_err());
    }
}
