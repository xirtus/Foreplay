// SPDX-License-Identifier: MPL-2.0
//! The Empire State Building, New York, 1931 (`foreplay-polyamour::skyline_empire`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published measures used (Wikipedia, "Empire State Building"; National Register of Historic
//! Places nomination 82001192): 1,250 ft to the roof of the 102nd floor, 1,454 ft to the tip of
//! the 203 ft pinnacle; the 86th-floor observatory at 1,050 ft; a five-storey base filling the
//! lot, 197.8 ft on Fifth Avenue; setbacks at the 6th, 21st, 25th, 30th, 72nd, 81st and 85th
//! floors; from the 30th floor up the 33rd and 34th Street faces are three sections, a central one
//! flanked by two projecting side sections; a mooring mast of four smaller and smaller rectangular
//! stages, then a round shaft with three overlapping metal wings at each corner, a top in three
//! parts and a truncated cone pierced by round openings, 33 ft wide at the 101st floor; Indiana
//! limestone piers, aluminium spandrels, nickel-chrome steel window frames standing slightly proud
//! of the stone, windows in sets of one, two or three between narrow and wide piers; black granite
//! storefronts; 6,514 windows.
//!
//! Estimated from photographs (not published): the lot length on 33rd and 34th Streets (424 ft
//! is the usual figure; sources differ), how far each setback steps in, the shaft plan (56 by
//! 40 m), floor heights, the heights of the mast stages, window size and bay width.
//!
//! Fifth Avenue is towards +x, 34th Street towards -z, 33rd Street towards +z.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::lathe;
use crate::skyline_chrysler::SkylineError;
use crate::skyline_kit::*;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

#[derive(Clone, Debug, PartialEq)]
pub struct EmpireSpec {
    /// Floors to the observatory: 86 (the mast holds the rest of the 102).
    pub floors: usize,
    /// The 86th-floor observatory: 1,050 ft.
    pub observatory: f64,
    pub ground_floor: f64,
    /// Lot: 197.8 ft on Fifth Avenue, about 424 ft on 33rd and 34th Streets.
    pub on_fifth: f64,
    pub on_34th: f64,
    /// Half sizes of the shaft from the 30th to the 71st floor.
    pub shaft_half: DVec2,
    /// Width of one bay (a pair of windows between wide piers).
    pub bay: f64,
    /// Roof of the mast (102nd floor): 1,250 ft.
    pub roof: f64,
    /// Tip of the pinnacle: 1,454 ft.
    pub tip: f64,
    /// Mast diameter at the 101st floor: 33 ft.
    pub mast_width: f64,
}

impl Default for EmpireSpec {
    fn default() -> Self {
        Self {
            floors: 86,
            observatory: 1050.0 * FT,
            ground_floor: 6.0,
            on_fifth: 197.8 * FT,
            on_34th: 424.0 * FT,
            shaft_half: DVec2::new(28.0, 20.0),
            bay: 4.5,
            roof: 1250.0 * FT,
            tip: 1454.0 * FT,
            mast_width: 33.0 * FT,
        }
    }
}

/// Measures of the built model, to hold against the published ones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EmpireFacts {
    pub tower: TowerFacts,
    /// Window sashes: two in each paired window.
    pub windows: usize,
    pub observatory: f64,
    pub roof: f64,
    pub tip: f64,
}

fn positive(what: &'static str, v: f64) -> Result<(), SkylineError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(SkylineError::BadSize(what))
    }
}

/// A rectangle whose two long faces (along x) have their middle third set back by `recess`:
/// a central section flanked by two projecting side sections. Corners notched by `notch`.
pub fn three_sections(c: DVec2, half: DVec2, recess: f64, notch: f64) -> Vec<DVec2> {
    let (x, z, k, r) = (half.x, half.y, notch, recess);
    let t = x / 3.0;
    [
        (-x + k, -z),
        (-t, -z),
        (-t, -z + r),
        (t, -z + r),
        (t, -z),
        (x - k, -z),
        (x - k, -z + k),
        (x, -z + k),
        (x, z - k),
        (x - k, z - k),
        (x - k, z),
        (t, z),
        (t, z - r),
        (-t, z - r),
        (-t, z),
        (-x + k, z),
        (-x + k, z - k),
        (-x, z - k),
        (-x, -z + k),
        (-x + k, -z + k),
    ]
    .iter()
    .map(|&(a, b)| c + DVec2::new(a, b))
    .collect()
}

pub fn empire(s: &EmpireSpec) -> Result<(BuildingModel, EmpireFacts), SkylineError> {
    for (w, v) in [
        ("observatory", s.observatory),
        ("ground_floor", s.ground_floor),
        ("on_fifth", s.on_fifth),
        ("on_34th", s.on_34th),
        ("shaft_half.x", s.shaft_half.x),
        ("shaft_half.y", s.shaft_half.y),
        ("bay", s.bay),
        ("roof", s.roof),
        ("tip", s.tip),
        ("mast_width", s.mast_width),
    ] {
        positive(w, v)?;
    }
    if s.floors < 40 {
        return Err(SkylineError::TooSmall("floors"));
    }
    if s.roof <= s.observatory + 10.0 || s.tip <= s.roof {
        return Err(SkylineError::TooSmall("roof"));
    }
    // ornament and skin hang on the frame; the frame sets its own pieces bearing
    let mut m = BuildingModel::default();
    let mut kit = Kit::default();
    // riveted steel frame on bays of about 26 ft (estimated), cinder-concrete floors, lift banks walled in hollow clay tile
    kit.frame = Some(Frame {
        column: Stuff::Steel,
        beam: Stuff::Steel,
        slab: Stuff::Concrete,
        core: Stuff::Terracotta,
        core_bears: false,
        grid: DVec2::splat(26.0 * FT),
        ..Frame::default()
    });
    // the 86th floor stands at `observatory`
    let n = s.floors;
    let typical = (s.observatory - s.ground_floor) / (n - 2) as f64;
    let lv = levels(n, s.ground_floor, typical);
    let f = |k: usize| (k * n / 86).clamp(1, n - 1);
    let c = DVec2::ZERO;
    let sh = s.shaft_half;
    // the lower block and setbacks scale with the shaft
    let kx = sh.x / 28.0;
    let kz = sh.y / 20.0;
    let lot = rect(c, DVec2::new(s.on_34th * 0.5, s.on_fifth * 0.5));
    let tiers = vec![
        Tier {
            outline: lot.clone(),
            floors: [0, f(5)],
        },
        Tier {
            outline: three_sections(
                c,
                DVec2::new(46.0 * kx, (s.on_fifth * 0.5 - 4.6).min(25.5 * kz)),
                2.0,
                3.0,
            ),
            floors: [f(5), f(20)],
        },
        Tier {
            outline: three_sections(c, DVec2::new(39.0 * kx, 23.5 * kz), 1.8, 3.0),
            floors: [f(20), f(24)],
        },
        Tier {
            outline: three_sections(c, DVec2::new(33.5 * kx, 22.0 * kz), 1.6, 2.6),
            floors: [f(24), f(29)],
        },
        Tier {
            outline: three_sections(c, sh, 1.5, 2.2),
            floors: [f(29), f(71)],
        },
        Tier {
            outline: three_sections(c, DVec2::new(22.0 * kx, 16.5 * kz), 1.2, 2.0),
            floors: [f(71), f(80)],
        },
        Tier {
            outline: notched(c, DVec2::new(15.5 * kx, 13.0 * kz), 1.8),
            floors: [f(80), f(84)],
        },
        Tier {
            outline: notched(c, DVec2::new(12.5 * kx, 11.0 * kz), 1.5),
            floors: [f(84), f(85)],
        },
    ];

    // limestone piers, aluminium spandrels set back, paired windows in steel frames standing out
    let window = Bays {
        bay: s.bay,
        window_w: 2.6,
        window_h: 1.95,
        sill: 0.8,
        end: 1.1,
        depth: 0.45,
        reveal: 0.02,
        lights: 2,
        rows: 2,
        pier: Stuff::Limestone,
        pier_tint: 0.0,
        spandrel: Stuff::Aluminium,
        // cast aluminium, dull
        spandrel_tint: 1.0,
        spandrel_out: -0.06,
        frame: Stuff::Stainless,
        glass: None,
        cut: None,
    };
    let f5 = f(5);
    let style = move |floor: usize, _e: usize, _t: &Tier| -> Floor {
        if floor == 0 {
            // black granite storefronts with aluminium frames
            return Floor::Bays(Bays {
                bay: 6.3,
                window_w: 4.6,
                window_h: 3.8,
                sill: 0.5,
                end: 1.4,
                lights: 3,
                pier: Stuff::Granite,
                pier_tint: 1.0,
                spandrel: Stuff::Granite,
                spandrel_tint: 1.0,
                spandrel_out: 0.0,
                frame: Stuff::Aluminium,
                ..window
            });
        }
        if floor < f5 {
            // floors 2 to 5: wide stone piers
            return Floor::Bays(Bays {
                bay: 6.3,
                window_w: 3.6,
                ..window
            });
        }
        Floor::Bays(window)
    };
    let mut tower = lay_tiers(&mut m, &mut kit, &tiers, &lv, &style, Stuff::Limestone);
    m.tint = 0.0;

    // ---- the Fifth Avenue entrance: two giant molded piers framing a three-storey screen
    let x5 = s.on_34th * 0.5;
    let top = lv[f(4)] - 0.4;
    for side in [-1.0, 1.0] {
        let z = side * 5.2;
        m.block(
            DVec3::new(x5 - 0.2, 0.0, z - 1.0),
            DVec3::new(x5 + 1.1, top + 2.2, z + 1.0),
            0.08,
            Stuff::Limestone,
        );
        // stepped cap
        m.block(
            DVec3::new(x5 - 0.1, top + 2.2, z - 0.8),
            DVec3::new(x5 + 0.9, top + 3.0, z + 0.8),
            0.05,
            Stuff::Limestone,
        );
    }
    m.block(
        DVec3::new(x5 + 0.02, 0.0, -4.2),
        DVec3::new(x5 + 0.12, top, 4.2),
        0.0,
        Stuff::Stainless,
    );
    let t = m.tint;
    m.tint = 5.0;
    for (i, &(z0, z1)) in [(-4.0, -1.4), (-1.3, 1.3), (1.4, 4.0)].iter().enumerate() {
        let _ = i;
        m.block(
            DVec3::new(x5 + 0.13, 0.05, z0),
            DVec3::new(x5 + 0.16, top - 0.3, z1),
            0.0,
            Stuff::Glass,
        );
    }
    m.tint = t;

    // ---- the 86th floor: a glazed observatory and an open terrace with a stone parapet
    let deck = lv[f(85)];
    let obs = notched(c, DVec2::new(9.0 * kx, 9.0 * kz), 1.4);
    let obs_tier = Tier {
        outline: obs.clone(),
        floors: [0, 1],
    };
    let obs_lv = [deck, deck + 4.2];
    let obs_style = move |_: usize, _: usize, _: &Tier| -> Floor {
        Floor::Bays(Bays {
            bay: 2.2,
            window_w: 1.8,
            window_h: 2.7,
            sill: 0.9,
            end: 0.6,
            lights: 1,
            rows: 3,
            ..window
        })
    };
    lay_tiers(
        &mut m,
        &mut kit,
        &[obs_tier],
        &obs_lv,
        &obs_style,
        Stuff::Limestone,
    );
    let terrace = grow(&tiers[7].outline, -0.35);
    let nt = terrace.len();
    for e in 0..nt {
        let fr = EdgeFrame::new(terrace[e], terrace[(e + 1) % nt]);
        kit.slab_in(
            &mut m,
            &fr,
            [0.0, fr.len],
            [deck, deck + 1.25],
            [-0.35, 0.0],
            Stuff::Limestone,
        );
    }

    // ---- the mooring mast
    let at = DVec3::new(c.x, 0.0, c.y);
    let base = deck + 4.2;
    let r = s.mast_width * 0.5;
    let span = s.roof - base;
    // four rectangular stages, each smaller
    let mut prof = vec![DVec2::new(8.0 * kx, base)];
    let stage = span * 0.07;
    for (i, h) in [8.0, 7.2, 6.4, 5.7].iter().enumerate() {
        let y0 = base + stage * i as f64;
        let w = h * kx.min(kz).max(r / 5.03 * 0.95);
        prof.push(DVec2::new(w, y0));
        prof.push(DVec2::new(w, y0 + stage));
        prof.push(DVec2::new(w * 0.92, y0 + stage));
    }
    prof.push(DVec2::new(0.0, base + stage * 4.0));
    m.once(square_lathe(&prof, at, 0.6), Stuff::Aluminium);
    // each stage: tall windows between ribs of polished steel on all four faces
    let mut ribs = Mesher::default();
    let mut panes = Mesher::default();
    for (i, h) in [8.0, 7.2, 6.4, 5.7].iter().enumerate() {
        let y0 = base + stage * i as f64;
        let w = h * kx.min(kz).max(r / 5.03 * 0.95);
        let count = ((2.0 * (w - 0.8)) / 1.5).floor().max(2.0) as usize;
        let pitch = 2.0 * (w - 0.8) / count as f64;
        for face in 0..4 {
            let a = FRAC_PI_2 * face as f64;
            let d = DVec3::new(a.cos(), 0.0, a.sin());
            let side = DVec3::new(-d.z, 0.0, d.x);
            let on = |u: f64, y: f64, out: f64| at + d * (w + out) + side * u + DVec3::Y * y;
            for k in 0..count {
                let u = -(w - 0.8) + pitch * (k as f64 + 0.5);
                let (g0, g1) = (u - pitch * 0.32, u + pitch * 0.32);
                // a pane 20 mm thick
                let mut q = vec![
                    on(g0, y0 + 0.9, 0.02),
                    on(g1, y0 + 0.9, 0.02),
                    on(g1, y0 + 0.9, 0.0),
                    on(g0, y0 + 0.9, 0.0),
                ];
                let up = DVec3::Y * (stage - 1.6);
                if (q[1] - q[0]).cross(q[2] - q[1]).dot(up) < 0.0 {
                    q.reverse();
                }
                panes.prism(&q, up);
            }
            for k in 0..=count {
                let u = -(w - 0.8) + pitch * k as f64;
                let mut q = vec![
                    on(u - 0.11, y0 + 0.4, 0.0),
                    on(u + 0.11, y0 + 0.4, 0.0),
                    on(u + 0.11, y0 + stage - 0.2, 0.0),
                    on(u - 0.11, y0 + stage - 0.2, 0.0),
                ];
                let up = d * 0.28;
                if (q[1] - q[0]).cross(q[2] - q[1]).dot(up) < 0.0 {
                    q.reverse();
                }
                ribs.prism(&q, up);
            }
        }
    }
    m.once(ribs.done(), Stuff::Stainless);
    let t = m.tint;
    m.tint = 5.0;
    m.once(panes.done(), Stuff::Glass);
    m.tint = t;
    let shaft0 = base + stage * 4.0;
    let shaft1 = s.roof - span * 0.2;
    // the round shaft, its glazed strips and the three wings at each corner
    m.once(
        lathe(
            &[
                DVec2::new(r, shaft0),
                DVec2::new(r, shaft1),
                DVec2::new(r * 0.82, shaft1 + 0.6),
                DVec2::new(0.0, shaft1 + 0.6),
            ],
            at,
            40,
        ),
        Stuff::Aluminium,
    );
    let t = m.tint;
    m.tint = 5.0;
    for k in 0..4 {
        let a = FRAC_PI_2 * k as f64;
        let d = DVec3::new(a.cos(), 0.0, a.sin());
        let side = DVec3::new(-d.z, 0.0, d.x);
        let p0 = at + d * (r + 0.03);
        let mut mm = Mesher::default();
        let (w, y0, y1) = (1.1, shaft0 + 2.0, shaft1 - 2.0);
        mm.flat(
            &[
                p0 - side * w + DVec3::Y * y0,
                p0 + side * w + DVec3::Y * y0,
                p0 + side * w + DVec3::Y * y1,
                p0 - side * w + DVec3::Y * y1,
            ],
            d,
            0.0,
        );
        m.once(mm.done(), Stuff::Glass);
    }
    m.tint = t;
    for k in 0..4 {
        let a = FRAC_PI_4 + FRAC_PI_2 * k as f64;
        let d = DVec3::new(a.cos(), 0.0, a.sin());
        let side = DVec3::new(-d.z, 0.0, d.x);
        for j in 0..3 {
            let jj = j as f64;
            // overlapping wings: each one shorter, set out a little further
            let (r0, r1) = (r * 0.85, r + 2.6 - jj * 0.55);
            let (y0, y1) = (shaft0 + jj * 1.4, shaft1 - 1.0 - jj * 3.2);
            let off = side * (jj - 1.0) * 0.55;
            let q = [
                at + d * r0 + off + DVec3::Y * y0,
                at + d * r1 + off + DVec3::Y * (y0 + 2.5),
                at + d * r1 + off + DVec3::Y * (y1 - 3.0),
                at + d * r0 + off + DVec3::Y * y1,
            ];
            let up = side * 0.22;
            let mut q: Vec<DVec3> = q.iter().map(|&p| p - up * 0.5).collect();
            if (q[1] - q[0]).cross(q[2] - q[1]).dot(up) < 0.0 {
                q.reverse();
            }
            let mut mm = Mesher::default();
            mm.prism(&q, up);
            m.once(mm.done(), Stuff::Stainless);
        }
    }
    // the top in three parts: a drum with round windows, a ring, and the truncated cone
    let top0 = shaft1 + 0.6;
    let drum = (s.roof - top0) * 0.45;
    m.once(
        lathe(
            &[
                DVec2::new(r * 0.82, top0),
                DVec2::new(r * 0.82, top0 + drum),
                DVec2::new(r * 0.9, top0 + drum),
                DVec2::new(r * 0.9, top0 + drum + 0.8),
                DVec2::new(r * 0.7, top0 + drum + 0.8),
                DVec2::new(r * 0.36, s.roof),
                DVec2::new(0.0, s.roof),
            ],
            at,
            40,
        ),
        Stuff::Aluminium,
    );
    let t = m.tint;
    m.tint = 5.0;
    for k in 0..8 {
        let a = PI * 0.25 * k as f64 + PI / 8.0;
        let d = DVec3::new(a.cos(), 0.0, a.sin());
        let cy = top0 + drum * 0.5;
        let p = at + d * (r * 0.82 + 0.02) + DVec3::Y * cy;
        let side = DVec3::new(-d.z, 0.0, d.x);
        let mut mm = Mesher::default();
        let ring: Vec<DVec3> = (0..16)
            .map(|i| {
                let b = 2.0 * PI * f64::from(i) / 16.0;
                p + side * b.cos() * 0.9 + DVec3::Y * b.sin() * 0.9
            })
            .collect();
        mm.flat(&ring, d, 0.0);
        m.once(mm.done(), Stuff::Glass);
    }
    m.tint = t;
    // the pinnacle: a steel mast with rings of antennas, to the tip
    let pin = s.tip - s.roof;
    let mut p = vec![DVec2::new(1.3, s.roof)];
    for (h, w) in [
        (0.08, 1.2),
        (0.08, 1.6),
        (0.12, 1.6),
        (0.12, 1.0),
        (0.45, 0.75),
        (0.45, 1.0),
        (0.49, 1.0),
        (0.49, 0.6),
        (0.8, 0.4),
        (0.8, 0.55),
        (0.83, 0.55),
        (0.83, 0.25),
        (1.0, 0.04),
    ] {
        p.push(DVec2::new(w, s.roof + pin * h));
    }
    p.push(DVec2::new(0.0, s.tip));
    m.once(lathe(&p, at, 16), Stuff::Steel);

    let (_, hi) = m.bounds().unwrap_or_default();
    tower.floors = 102;
    tower.top_floor = lv[n - 1];
    Ok((
        m,
        EmpireFacts {
            windows: kit.windows_laid * 2,
            tower,
            observatory: deck,
            roof: s.roof,
            tip: hi.y,
        },
    ))
}

/// The Empire State Building as built.
pub fn empire_state_building() -> Result<BuildingModel, SkylineError> {
    Ok(empire(&EmpireSpec::default())?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empire_meets_published_measures() {
        let (m, f) = empire(&EmpireSpec::default()).unwrap();
        // Wikipedia "Empire State Building": tip 1,454 ft, roof 1,250 ft, observatory 1,050 ft
        assert!((f.tip / (1454.0 * FT) - 1.0).abs() < 0.02, "tip {}", f.tip);
        assert!(
            (f.roof / (1250.0 * FT) - 1.0).abs() < 0.02,
            "roof {}",
            f.roof
        );
        assert!(
            (f.observatory / (1050.0 * FT) - 1.0).abs() < 0.02,
            "86th {}",
            f.observatory
        );
        assert_eq!(f.tower.floors, 102);
        // 6,514 windows
        assert!(
            (f.windows as f64 / 6514.0 - 1.0).abs() < 0.05,
            "{} windows",
            f.windows
        );
        // demolish-anything: up to 60,000 pieces, 20,000 of them bearing; a storey for every
        // floor; the frame bears, the skin hangs
        let bearing = m.pieces.iter().filter(|p| p.bears).count();
        assert!(m.pieces.len() <= 60_000, "{} pieces", m.pieces.len());
        assert!(bearing <= 20_000 && bearing > 5_000, "{bearing} bearing");
        assert!(
            m.pieces
                .iter()
                .all(|p| (p.storey as usize) < m.storeys.len())
        );
        let boxes = m.boxes();
        assert!(
            boxes
                .iter()
                .all(|b| !b.bears || matches!(b.stuff, Stuff::Steel | Stuff::Concrete))
        );
        let (lo, hi) = m.bounds().unwrap();
        // the lot: 197.8 ft on Fifth Avenue
        assert!(
            ((hi.z - lo.z) / (197.8 * FT) - 1.0).abs() < 0.02,
            "{lo} {hi}"
        );
    }

    #[test]
    fn empire_builds_at_other_sizes_and_repeats() {
        for k in [0.6, 1.4] {
            let s = EmpireSpec {
                on_fifth: 197.8 * FT * k,
                on_34th: 424.0 * FT * k,
                shaft_half: DVec2::new(28.0, 20.0) * k,
                ..Default::default()
            };
            let (m, f) = empire(&s).unwrap();
            assert!(m.pieces.len() > 1000);
            assert!(f.windows > 1000);
        }
        let a = empire(&EmpireSpec::default()).unwrap().0;
        let b = empire(&EmpireSpec::default()).unwrap().0;
        assert_eq!(a.pieces, b.pieces);
        assert!(
            empire(&EmpireSpec {
                bay: 0.0,
                ..Default::default()
            })
            .is_err()
        );
    }
}
