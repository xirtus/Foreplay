// SPDX-License-Identifier: MPL-2.0
//! The Transamerica Pyramid, San Francisco, 1972 (`foreplay-polyamour::skyline_transamerica`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published measures used (Wikipedia, "Transamerica Pyramid"; dialectrix.com pyramid notes):
//! 853 ft to the top, top floor at 695 ft, 48 floors; a square base of 145 ft and a smallest
//! floor of 45 ft a side; the top 212 ft is the spire, clad in aluminium panels, with a glass cap
//! holding the beacon; two wings, the elevator shaft on the east and a stair and smoke tower on the
//! west; precast panels faced with crushed quartz, which gives the light colour; 3,678 windows,
//! most of them pivoting; a four-storey base.
//!
//! Estimated from photographs (not published): the height of the base truss and its legs, where
//! the wings begin and end and how wide they are, storey heights, window size.
//!
//! Montgomery Street is towards -x, Washington Street towards -z, Clay Street towards +z.

use crate::building_model::{BuildingModel, Stuff};
use crate::skyline_chrysler::SkylineError;
use crate::skyline_kit::*;
use bevy_math::{DVec2, DVec3};

#[derive(Clone, Debug, PartialEq)]
pub struct TransamericaSpec {
    /// 48 floors, the top one at 695 ft.
    pub floors: usize,
    pub top_floor: f64,
    /// Tip of the spire: 853 ft; the spire is its top 212 ft.
    pub tip: f64,
    pub spire: f64,
    /// Sides of the base and of the smallest floor: 145 ft and 45 ft.
    pub base: f64,
    pub smallest: f64,
    /// Height of the base truss over the street.
    pub truss: f64,
    /// Window pitch along a floor.
    pub pitch: f64,
    /// Wings: distance of their outer face from the middle, their width and top.
    pub wing_out: f64,
    pub wing_width: f64,
    pub wing_top: f64,
}

impl Default for TransamericaSpec {
    fn default() -> Self {
        Self {
            floors: 48,
            top_floor: 695.0 * FT,
            tip: 853.0 * FT,
            spire: 212.0 * FT,
            base: 145.0 * FT,
            smallest: 45.0 * FT,
            truss: 52.0 * FT,
            pitch: 1.29,
            wing_out: 44.0 * FT,
            wing_width: 22.0 * FT,
            wing_top: 745.0 * FT,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TransamericaFacts {
    pub floors: usize,
    pub top_floor: f64,
    pub tip: f64,
    pub windows: usize,
    pub base: f64,
    pub smallest: f64,
}

fn positive(what: &'static str, v: f64) -> Result<(), SkylineError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(SkylineError::BadSize(what))
    }
}

pub fn transamerica(
    s: &TransamericaSpec,
) -> Result<(BuildingModel, TransamericaFacts), SkylineError> {
    for (w, v) in [
        ("top_floor", s.top_floor),
        ("tip", s.tip),
        ("spire", s.spire),
        ("base", s.base),
        ("smallest", s.smallest),
        ("truss", s.truss),
        ("pitch", s.pitch),
        ("wing_out", s.wing_out),
        ("wing_width", s.wing_width),
        ("wing_top", s.wing_top),
    ] {
        positive(w, v)?;
    }
    if s.floors < 10 || s.smallest >= s.base || s.tip <= s.top_floor || s.spire >= s.tip {
        return Err(SkylineError::TooSmall("floors"));
    }
    // the frame and the base truss bear; the quartz skin, glass and spire do not
    let mut m = BuildingModel::default();
    let mut kit = Kit::default();
    let (b, t) = (s.base * 0.5, s.smallest * 0.5);
    // the sides lean in from the base to the smallest floor
    let lean = ((b - t) / s.top_floor).atan();
    let half = |y: f64| b - y * lean.tan();
    let typical = (s.top_floor - s.truss) / (s.floors - 2) as f64;
    let lv: Vec<f64> = (0..=s.floors)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                s.truss + typical * (i - 1) as f64
            }
        })
        .collect();
    // Photographs show quartz panels and windows up to the top floor and aluminium above it, so
    // the published 212 ft spire is taken to count the hidden plant storeys behind its base.
    let spire0 = (s.tip - s.spire).max(lv[s.floors]);
    let base_sq = rect(DVec2::ZERO, DVec2::splat(b));
    let mut windows = 0;

    // ---- the faces: quartz-faced precast panels leaning in, deep-set windows
    let (wh, sill) = (1.7, 0.95);
    for e in 0..4 {
        let fr = EdgeFrame::new(base_sq[e], base_sq[(e + 1) % 4]);
        for f in 1..s.floors {
            let (y0, y1) = (lv[f], lv[f + 1]);
            if y1 > spire0 + 0.01 {
                break;
            }
            m.storey = f as u16;
            let (h0, h1) = (half(y0), half(y1));
            // along the face, measured from the base corner, the floor runs from b - h to b + h
            let (u0, u1) = (b - h0, b + h0);
            let w = 2.0 * h1;
            let n = ((w - 1.2) / s.pitch).floor().max(1.0) as usize;
            let pitch = (w - 1.2) / n as f64;
            let ww = (pitch - 0.4).max(0.4);
            let start = b - h1 + 0.6;
            m.tint = 4.0;
            // spandrel, header and the end piers follow the hips exactly (no steps up the edges)
            let (hm0, hm1) = (half(y0 + sill), half(y0 + sill + wh));
            let mut mm = Mesher::default();
            panel(
                &mut mm,
                &fr,
                lean,
                [u0, u1],
                [b - hm0, b + hm0],
                [y0, y0 + sill],
            );
            panel(
                &mut mm,
                &fr,
                lean,
                [b - hm1, b + hm1],
                [b - h1, b + h1],
                [y0 + sill + wh, y1],
            );
            let (first, last) = (
                start + pitch * 0.5 - ww * 0.5,
                start + pitch * (n as f64 - 0.5) + ww * 0.5,
            );
            panel(
                &mut mm,
                &fr,
                lean,
                [b - hm0, first],
                [b - hm1, first],
                [y0 + sill, y0 + sill + wh],
            );
            panel(
                &mut mm,
                &fr,
                lean,
                [last, b + hm0],
                [last, b + hm1],
                [y0 + sill, y0 + sill + wh],
            );
            m.once(mm.done(), Stuff::Concrete);
            // piers between the windows
            for k in 1..n {
                let c = start + pitch * k as f64;
                kit.leaning(
                    &mut m,
                    &fr,
                    [c - (pitch - ww) * 0.5, c + (pitch - ww) * 0.5],
                    [y0 + sill, y0 + sill + wh],
                    [-1.0, 0.0],
                    lean,
                    Stuff::Concrete,
                );
            }
            m.tint = 5.0;
            for k in 0..n {
                let c = start + pitch * (k as f64 + 0.5);
                kit.leaning(
                    &mut m,
                    &fr,
                    [c - ww * 0.5, c + ww * 0.5],
                    [y0 + sill, y0 + sill + wh],
                    [-0.86, -0.83],
                    lean,
                    Stuff::Glass,
                );
                windows += 1;
                // a sill that stands out of the reveal and throws a shadow line
                m.tint = 4.0;
                kit.leaning(
                    &mut m,
                    &fr,
                    [c - ww * 0.5 - 0.06, c + ww * 0.5 + 0.06],
                    [y0 + sill - 0.12, y0 + sill],
                    [-0.84, 0.10],
                    lean,
                    Stuff::Concrete,
                );
                m.tint = 5.0;
            }
        }
    }
    m.tint = 0.0;
    // the frame inside: a storey at a time, each floor the size of the faces at its ceiling, on
    // column lines shared by every floor; the lifts and stairs are in the wings, so no core.
    // The lobby under the truss has its own tall columns.
    let frame = Frame {
        column: Stuff::Steel,
        beam: Stuff::Steel,
        slab: Stuff::Concrete,
        core: Stuff::Concrete,
        core_bears: true,
        grid: DVec2::splat(8.0),
        origin: DVec2::ZERO,
        core_share: DVec2::ZERO,
        column_min: 0.35,
        column_max: 0.8,
        slab_thick: 0.2,
    };
    let top_f = (1..s.floors)
        .take_while(|&f| lv[f + 1] <= spire0 + 0.01)
        .last()
        .unwrap_or(1);
    let mut tiers = vec![Tier {
        outline: rect(DVec2::ZERO, DVec2::splat(b - 4.5)),
        floors: [0, 1],
    }];
    for f in 1..=top_f {
        tiers.push(Tier {
            outline: rect(DVec2::ZERO, DVec2::splat(half(lv[f + 1]) - 0.3)),
            floors: [f, f + 1],
        });
    }
    for (ti, tr) in tiers.iter().enumerate() {
        let f = tr.floors[0];
        note_storey(&mut m, f, &tr.outline, lv[f], lv[f + 1] - lv[f]);
        lay_frame(&mut m, &mut kit, &frame, &tiers, ti, &lv);
    }

    // ---- the spire: aluminium panels on a steeper pyramid, a glass cap for the beacon
    let s0 = half(spire0);
    let cap = s.tip - 6.0;
    let mut prof = vec![DVec2::new(s0, spire0), DVec2::new(1.1, cap)];
    prof.push(DVec2::new(0.0, cap));
    // aluminium panels; tint 2 has the renderer draw their joints
    m.tint = 2.0;
    m.once(square_lathe(&prof, DVec3::ZERO, 0.0), Stuff::Aluminium);
    m.tint = 6.0;
    m.once(
        square_lathe(
            &[
                DVec2::new(1.1, cap),
                DVec2::new(0.9, cap + 3.0),
                DVec2::new(0.0, s.tip),
            ],
            DVec3::ZERO,
            0.0,
        ),
        Stuff::Glass,
    );
    m.tint = 0.0;

    // ---- the wings: elevators east, stairs and smoke tower west; upright faces that stand
    // proud of the leaning sides as the pyramid narrows
    let wing_start = ((b - s.wing_out) / lean.tan()).max(s.truss);
    for side in [-1.0, 1.0] {
        let x_out = side * s.wing_out;
        let x_in = side * (s.wing_out - 6.0).min(half(s.wing_top) - 1.0).max(1.0);
        let (xa, xb) = (x_out.min(x_in), x_out.max(x_in));
        let hw = s.wing_width * 0.5;
        // sloped top: falls outward
        let top = s.wing_top;
        let shape = vec![
            DVec2::new(xa, -hw),
            DVec2::new(xb, -hw),
            DVec2::new(xb, hw),
            DVec2::new(xa, hw),
        ];
        // the shaft walls, concrete, a storey and at most 3 m a panel
        m.bears = true;
        let mut y = wing_start - 2.0;
        let mut f = lv
            .iter()
            .position(|&l| l > y)
            .unwrap_or(1)
            .saturating_sub(1);
        while y < top - 4.0 - 0.1 {
            let y1 = lv
                .get(f + 1)
                .copied()
                .unwrap_or(top - 4.0)
                .min(top - 4.0)
                .max(y + 0.5);
            m.storey = f.min(m.storeys.len().saturating_sub(1)) as u16;
            for e in 0..4 {
                let fr = EdgeFrame::new(shape[e], shape[(e + 1) % 4]);
                let k = (fr.len / 3.0).ceil().max(1.0) as usize;
                for i in 0..k {
                    let (u0, u1) = (
                        fr.len * i as f64 / k as f64,
                        fr.len * (i + 1) as f64 / k as f64,
                    );
                    kit.slab_in(&mut m, &fr, [u0, u1], [y, y1], [-0.3, 0.0], Stuff::Concrete);
                }
            }
            y = y1;
            f += 1;
        }
        m.bears = false;
        let roof = vec![
            DVec3::new(x_in, top, -hw),
            DVec3::new(x_out, top - 4.0, -hw),
            DVec3::new(x_out, top - 4.0, hw),
            DVec3::new(x_in, top, hw),
        ];
        let mut mm = Mesher::default();
        let down = DVec3::new(0.0, -4.0, 0.0);
        let _ = down;
        let mut bottom = roof.clone();
        let up = DVec3::Y * 0.4;
        if (bottom[1] - bottom[0]).cross(bottom[2] - bottom[1]).dot(up) < 0.0 {
            bottom.reverse();
        }
        mm.prism(&bottom, up);
        m.once(mm.done(), Stuff::Aluminium);
        // a few slot windows on the stair wing, grooves on both
        let fr = if side > 0.0 {
            EdgeFrame::new(DVec2::new(xb, -hw), DVec2::new(xb, hw))
        } else {
            EdgeFrame::new(DVec2::new(xa, hw), DVec2::new(xa, -hw))
        };
        for k in 0..5 {
            let u = s.wing_width * (k as f64 + 0.5) / 5.0;
            // in storey lengths
            let mut y = wing_start;
            while y < top - 4.0 - 0.1 {
                let y1 = (y + typical).min(top - 4.0);
                kit.slab_in(
                    &mut m,
                    &fr,
                    [u - 0.12, u + 0.12],
                    [y, y1],
                    [-0.05, 0.12],
                    Stuff::Concrete,
                );
                y = y1;
            }
        }
        if side < 0.0 {
            m.tint = 5.0;
            let mut y = wing_start + 2.0;
            while y < top - 8.0 {
                kit.slab_in(
                    &mut m,
                    &fr,
                    [s.wing_width * 0.5 - 0.5, s.wing_width * 0.5 + 0.5],
                    [y, y + 1.6],
                    [0.0, 0.03],
                    Stuff::Glass,
                );
                y += typical * 2.0;
            }
            m.tint = 0.0;
        }
    }

    // ---- the base truss: legs leaning together in Vs on every side, the lobby glass behind
    m.storey = 0;
    m.bears = true;
    let legs = 8;
    for e in 0..4 {
        let fr = EdgeFrame::new(base_sq[e], base_sq[(e + 1) % 4]);
        let span = fr.len / legs as f64;
        for k in 0..legs {
            let u = span * k as f64;
            // a V: two legs from the ground meeting the truss top half a span apart
            for (a, c) in [(u + 0.6, u + span * 0.5), (u + span - 0.6, u + span * 0.5)] {
                let n = 10;
                for j in 0..n {
                    let (t0, t1) = (j as f64 / n as f64, (j + 1) as f64 / n as f64);
                    let (ua, ub) = (a + (c - a) * t0, a + (c - a) * t1);
                    let (ya, yb) = (s.truss * t0, s.truss * t1);
                    kit.leaning(
                        &mut m,
                        &fr,
                        [ua.min(ub) - 0.45, ua.max(ub) + 0.45],
                        [ya, yb],
                        [-0.9, 0.0],
                        lean,
                        Stuff::Concrete,
                    );
                }
            }
        }
        // the truss chord over the legs
        kit.leaning(
            &mut m,
            &fr,
            [-0.5, fr.len + 0.5],
            [s.truss - 1.4, s.truss],
            [-1.0, 0.1],
            lean,
            Stuff::Concrete,
        );
    }
    m.bears = false;
    m.tint = 5.0;
    let lobby = rect(DVec2::ZERO, DVec2::splat(b - 4.5));
    for e in 0..4 {
        let fr = EdgeFrame::new(lobby[e], lobby[(e + 1) % 4]);
        kit.slab_in(
            &mut m,
            &fr,
            [0.0, fr.len],
            [0.0, s.truss - 1.5],
            // standing on the edge of the lobby floor
            [-0.33, -0.30],
            Stuff::Glass,
        );
    }
    m.tint = 0.0;

    let (_, hi) = m.bounds().unwrap_or_default();
    Ok((
        m,
        TransamericaFacts {
            floors: s.floors,
            top_floor: lv[s.floors - 1],
            tip: hi.y,
            windows,
            base: s.base,
            smallest: 2.0 * half(s.top_floor),
        },
    ))
}

/// A panel lying in a face that leans in by `lean`, 0.45 m thick: `bottom` and `top` are its
/// ends along the face at heights `y`.
fn panel(mm: &mut Mesher, fr: &EdgeFrame, lean: f64, bottom: [f64; 2], top: [f64; 2], y: [f64; 2]) {
    let on = |u: f64, h: f64| fr.at(u, h, -h * lean.tan());
    let out = fr.at(0.0, 0.0, 1.0) - fr.at(0.0, 0.0, 0.0);
    let n = out * lean.cos() + DVec3::Y * lean.sin();
    let up = -n * 1.0;
    let mut q = vec![
        on(bottom[0], y[0]),
        on(bottom[1], y[0]),
        on(top[1], y[1]),
        on(top[0], y[1]),
    ];
    if (q[1] - q[0]).cross(q[2] - q[1]).dot(up) < 0.0 {
        q.reverse();
    }
    mm.prism(&q, up);
}

/// The Transamerica Pyramid as built.
pub fn transamerica_pyramid() -> Result<BuildingModel, SkylineError> {
    Ok(transamerica(&TransamericaSpec::default())?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transamerica_meets_published_measures() {
        let (m, f) = transamerica(&TransamericaSpec::default()).unwrap();
        // Wikipedia "Transamerica Pyramid": 853 ft, top floor 695 ft, 48 floors, 3,678 windows
        assert!((f.tip / (853.0 * FT) - 1.0).abs() < 0.02, "tip {}", f.tip);
        assert!(
            (f.top_floor / (695.0 * FT) - 1.0).abs() < 0.02,
            "{}",
            f.top_floor
        );
        assert_eq!(f.floors, 48);
        assert!(
            (f.windows as f64 / 3678.0 - 1.0).abs() < 0.05,
            "{} windows",
            f.windows
        );
        // 145 ft base, 45 ft smallest floor
        assert!((f.smallest / (45.0 * FT) - 1.0).abs() < 0.02);
        let (lo, hi) = m.bounds().unwrap();
        assert!(
            ((hi.x - lo.x) / (145.0 * FT) - 1.0).abs() < 0.03,
            "{lo} {hi}"
        );
        // demolish-anything: up to 60,000 pieces, 20,000 bearing; the frame bears, the skin hangs
        let bearing = m.pieces.iter().filter(|p| p.bears).count();
        assert!(m.pieces.len() <= 60_000, "{} pieces", m.pieces.len());
        assert!(bearing <= 20_000 && bearing > 2_000, "{bearing} bearing");
        assert!(
            m.pieces
                .iter()
                .all(|p| (p.storey as usize) < m.storeys.len())
        );
        assert!(
            m.boxes()
                .iter()
                .all(|b| !b.bears || matches!(b.stuff, Stuff::Steel | Stuff::Concrete))
        );
    }

    #[test]
    fn transamerica_builds_at_other_sizes_and_repeats() {
        for k in [0.6, 1.4] {
            let s = TransamericaSpec {
                base: 145.0 * FT * k,
                smallest: 45.0 * FT * k,
                wing_out: 44.0 * FT * k,
                wing_width: 22.0 * FT * k,
                ..Default::default()
            };
            let (m, f) = transamerica(&s).unwrap();
            assert!(m.pieces.len() > 1000);
            assert!(f.windows > 500);
        }
        let a = transamerica(&TransamericaSpec::default()).unwrap().0;
        let b = transamerica(&TransamericaSpec::default()).unwrap().0;
        assert_eq!(a.pieces, b.pieces);
        assert!(
            transamerica(&TransamericaSpec {
                pitch: 0.0,
                ..Default::default()
            })
            .is_err()
        );
    }
}
