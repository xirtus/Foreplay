// SPDX-License-Identifier: MPL-2.0
//! The Chrysler Building, New York, 1930 (`foreplay-polyamour::skyline_chrysler`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published measures used (Wikipedia, "Chrysler Building", and the 1930 description by its
//! architect quoted there): 319 m to the tip, roof 282 m, top floor 274 m, 77 floors; a lot of
//! 61 m on Lexington Avenue, 51 m on 42nd Street and 62 m on 43rd Street; setbacks at floors 16,
//! 18, 23, 28 and 31 with a U-shaped light court above the 4th; no setbacks from 31 to 60, then a
//! cross-shaped shaft; a crown of seven terraced arches with triangular windows, all of
//! chromium-nickel stainless steel like the window frames; radiator-cap ornaments and a hubcap
//! frieze at the 31st floor; eagles at the 61st; black granite at the street, white marble on
//! floors 2 to 4, white brick above, grey and black brick on 24 to 27, grey and white stripes on the
//! shaft; 3,862 windows.
//!
//! Estimated from photographs (not published): how far each setback steps in, the shaft width
//! (29.5 m), the arch radii and springing heights of the crown tiers, window size and bay width.
//!
//! Lexington Avenue is towards +x, 42nd Street towards +z, 43rd Street towards -z.

use crate::building_model::{BuildingModel, Stuff};
use crate::building_trim::{lathe, soft_box};
use crate::iron_glass::{part_one, put};
use crate::skyline_kit::*;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

#[derive(Clone, Debug, PartialEq)]
pub struct ChryslerSpec {
    /// Floors: 77.
    pub floors: usize,
    /// Top floor at 899 ft.
    pub top_floor: f64,
    pub ground_floor: f64,
    /// Lot sides: 201 ft on Lexington, 167 ft on 42nd, 205 ft on 43rd.
    pub lexington: f64,
    pub on_42nd: f64,
    pub on_43rd: f64,
    /// Half width of the shaft from floor 31 to 60.
    pub shaft_half: f64,
    /// Bay width of the windows aimed at.
    pub bay: f64,
    /// Terraced arches of the crown: seven.
    pub crown_tiers: usize,
    /// Top of the crown (the roof): 925 ft.
    pub roof: f64,
    /// Tip of the needle: 1,046 ft.
    pub tip: f64,
}

impl Default for ChryslerSpec {
    fn default() -> Self {
        Self {
            floors: 77,
            top_floor: 899.0 * FT,
            ground_floor: 6.0,
            lexington: 201.0 * FT,
            on_42nd: 167.0 * FT,
            on_43rd: 205.0 * FT,
            shaft_half: 14.75,
            bay: 2.64,
            crown_tiers: 7,
            roof: 925.0 * FT,
            tip: 1046.0 * FT,
        }
    }
}

/// Measures of the built model, to hold against the published ones.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChryslerFacts {
    pub tower: TowerFacts,
    pub crown_windows: usize,
    pub tip: f64,
    pub roof: f64,
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum SkylineError {
    #[error("{0} must be a positive finite number; set it to a size in metres")]
    BadSize(&'static str),
    #[error("{0} is too small for the floors above it; make it larger")]
    TooSmall(&'static str),
}

fn positive(what: &'static str, v: f64) -> Result<(), SkylineError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(SkylineError::BadSize(what))
    }
}

/// Floor index where each setback starts, scaled to the number of floors.
fn at_floor(s: &ChryslerSpec, f: usize) -> usize {
    (f * s.floors / 77).clamp(1, s.floors)
}

pub fn chrysler(s: &ChryslerSpec) -> Result<(BuildingModel, ChryslerFacts), SkylineError> {
    for (w, v) in [
        ("top_floor", s.top_floor),
        ("ground_floor", s.ground_floor),
        ("lexington", s.lexington),
        ("on_42nd", s.on_42nd),
        ("on_43rd", s.on_43rd),
        ("shaft_half", s.shaft_half),
        ("bay", s.bay),
        ("roof", s.roof),
        ("tip", s.tip),
    ] {
        positive(w, v)?;
    }
    if s.floors < 20 || s.crown_tiers == 0 {
        return Err(SkylineError::TooSmall("floors"));
    }
    if s.roof <= s.top_floor || s.tip <= s.roof {
        return Err(SkylineError::TooSmall("roof"));
    }
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut kit = Kit::default();
    let typical = (s.top_floor - s.ground_floor) / (s.floors - 2) as f64;
    let lv = levels(s.floors, s.ground_floor, typical);

    // the lot: Lexington is the east side, full length; 43rd (north) is longer than 42nd (south)
    let (hz, east) = (s.lexington * 0.5, s.on_43rd * 0.5);
    let lot = vec![
        DVec2::new(east - s.on_43rd, -hz),
        DVec2::new(east, -hz),
        DVec2::new(east, hz),
        DVec2::new(east - s.on_42nd, hz),
    ];
    // U-shaped light court in the west side above the 4th floor
    let west = |z: f64| lot[3].x + (lot[0].x - lot[3].x) * (hz - z) / (2.0 * hz);
    let court_half = s.lexington * 0.16;
    let court_deep = s.on_42nd * 0.2;
    let court = vec![
        lot[0],
        lot[1],
        lot[2],
        lot[3],
        DVec2::new(west(court_half), court_half),
        DVec2::new(west(court_half) + court_deep, court_half),
        DVec2::new(west(court_half) + court_deep, -court_half),
        DVec2::new(west(-court_half), -court_half),
    ];
    // the tower stands over the middle of the Lexington front
    let c = DVec2::new(east - s.lexington * 0.5 + 1.0, 0.0);
    let h = s.shaft_half;
    let f = |n| at_floor(s, n);
    let tiers = vec![
        Tier {
            outline: lot.clone(),
            floors: [0, f(4)],
        },
        Tier {
            outline: court.clone(),
            floors: [f(4), f(16)],
        },
        Tier {
            outline: grow(&court, -2.4),
            floors: [f(16), f(18)],
        },
        Tier {
            outline: notched(c, DVec2::new(h + 9.5, h + 9.0), 2.2),
            floors: [f(18), f(23)],
        },
        Tier {
            outline: notched(c, DVec2::splat(h + 5.6), 1.8),
            floors: [f(23), f(28)],
        },
        Tier {
            outline: notched(c, DVec2::splat(h + 3.2), 1.6),
            floors: [f(28), f(31)],
        },
        Tier {
            outline: notched(c, DVec2::splat(h), 1.6),
            floors: [f(31), f(60)],
        },
        Tier {
            outline: notched(c, DVec2::splat(h - 1.2), 3.6),
            floors: [f(60), f(66)],
        },
    ];

    let window = Bays {
        bay: s.bay,
        window_w: 1.22,
        window_h: 1.78,
        sill: 0.86,
        end: 0.7,
        depth: 0.45,
        reveal: 0.13,
        lights: 1,
        rows: 2,
        pier: Stuff::Brick,
        pier_tint: 0.0,
        spandrel: Stuff::Brick,
        spandrel_tint: 0.0,
        spandrel_out: 0.0,
        frame: Stuff::Stainless,
    };
    let (f4, f20, f23, f24, f28, f30, f31, f60) =
        (f(4), f(20), f(23), f(24), f(28), f(30), f(31), f(60));
    let fl = s.floors;
    let style = move |floor: usize, _e: usize, _t: &Tier| -> Floor {
        if floor == 0 {
            // black granite and wide shop windows at the street
            return Floor::Bays(Bays {
                bay: 4.2,
                window_w: 3.1,
                window_h: 3.9,
                sill: 0.55,
                end: 1.2,
                lights: 3,
                rows: 2,
                pier: Stuff::Granite,
                pier_tint: 1.0,
                spandrel: Stuff::Granite,
                spandrel_tint: 1.0,
                ..window
            });
        }
        if floor < f4 {
            return Floor::Bays(Bays {
                pier: Stuff::Marble,
                spandrel: Stuff::Marble,
                window_h: 2.0,
                sill: 0.8,
                ..window
            });
        }
        if floor == f30 {
            // the hubcap frieze: a dark brick band; the hubcaps are laid on it afterwards
            return Floor::Blank(Stuff::Brick, 2.0, 0.45);
        }
        let mut b = window;
        if (f24..f28).contains(&floor) {
            // grey and black brick bands
            b.pier_tint = 1.0;
            b.spandrel_tint = 2.0;
        } else if (f20..f23).contains(&floor) {
            b.spandrel = Stuff::Aluminium;
            b.spandrel_out = -0.03;
        } else if (f31..f60).contains(&floor) {
            // the shaft: white piers, grey spandrels, so the windows read as grey stripes
            b.spandrel_tint = 1.0;
        } else if floor >= f60 && floor < fl {
            b.spandrel_tint = 1.0;
        }
        Floor::Bays(b)
    };
    let mut tower = lay_tiers(&mut m, &mut kit, &tiers, &lv, &style, Stuff::Brick);
    m.tint = 0.0;

    // ---- entrances: three storeys on Lexington and on 42nd, one on 43rd
    entrance(
        &mut m,
        &mut kit,
        &EdgeFrame::new(lot[1], lot[2]),
        s.lexington * 0.5,
        lv[3] - 0.6,
    );
    entrance(
        &mut m,
        &mut kit,
        &EdgeFrame::new(lot[2], lot[3]),
        s.on_42nd * 0.5,
        lv[3] - 0.6,
    );
    entrance(
        &mut m,
        &mut kit,
        &EdgeFrame::new(lot[0], lot[1]),
        s.on_43rd * 0.55,
        lv[1] - 0.4,
    );

    // ---- hubcaps on the frieze and winged radiator caps on the corners of the 31st floor
    let frieze = &tiers[5];
    let y_band = lv[f30];
    let band_h = lv[f30 + 1] - y_band;
    let hubcap = part_one(&mut m, hubcap_mesh(band_h * 0.34), Stuff::Stainless);
    let n = frieze.outline.len();
    for e in 0..n {
        let fr = EdgeFrame::new(frieze.outline[e], frieze.outline[(e + 1) % n]);
        let count = (fr.len / 3.0).floor() as usize;
        for i in 0..count {
            let u = fr.len * (i as f64 + 0.5) / count as f64;
            put(
                &mut m,
                hubcap,
                fr.at(u, y_band + band_h * 0.5, 0.0),
                fr.window_turn(),
            );
        }
    }
    let cap = part_one(&mut m, radiator_cap_mesh(), Stuff::Stainless);
    let fh = s.shaft_half + 3.2;
    for k in 0..4 {
        let a = FRAC_PI_4 + FRAC_PI_2 * k as f64;
        let d = DVec2::new(a.cos(), a.sin());
        let p = c + DVec2::new(d.x.signum(), d.y.signum()) * (fh - 0.25);
        put(
            &mut m,
            cap,
            DVec3::new(p.x, lv[f31] + 1.25, p.y),
            DMat3::from_rotation_y(-a),
        );
    }

    // ---- eagles at the 61st floor, two on each corner of the shaft
    let eagle = part_one(&mut m, eagle_mesh(), Stuff::Stainless);
    for k in 0..4 {
        let a = FRAC_PI_4 + FRAC_PI_2 * k as f64;
        let sx = a.cos().signum();
        let sz = a.sin().signum();
        for side in [-1.0, 1.0] {
            let yaw = a + side * 0.32;
            let corner = c + DVec2::new(sx, sz) * (s.shaft_half - 1.6);
            let off = DVec2::new(sx * (side + 1.0) * 0.5, sz * (1.0 - side) * 0.5) * 1.3;
            let p = corner + off;
            put(
                &mut m,
                eagle,
                DVec3::new(p.x, lv[f60] + 1.25, p.y),
                DMat3::from_rotation_y(-yaw),
            );
        }
    }

    // ---- the crown: seven groin-vaulted arches, each smaller and higher, in stainless steel
    let crown_base = lv[f(66)];
    let tiers_n = s.crown_tiers;
    let top_half = 3.7;
    let first_half = s.shaft_half - 2.35;
    // the arches nest like a sunburst: each crescent as thick at the top as the steps at the
    // sides are wide, so the tops rise by `rise` and the springings by `rise + step`
    let n1 = (tiers_n.max(2) - 1) as f64;
    let step = (first_half - top_half) / n1;
    let rise = step * 2.4;
    let mut arches: Vec<(f64, f64)> = Vec::new();
    for k in 0..tiers_n {
        let back = (tiers_n - 1 - k) as f64;
        let w = top_half + step * back;
        let top = s.roof - rise * back;
        arches.push((w, top - w));
    }
    let first_spring = arches[0].1;
    let mut crown_windows = 0;
    // a plinth between the shaft and the first arch
    let plinth = notched(c, DVec2::splat(first_half + 0.4), 1.2);
    m.once(
        floor_plate(&plinth, crown_base, crown_base + 1.2, 0.02),
        Stuff::Brick,
    );
    // the top floors under the arches, in brick with windows
    let y = crown_base + 1.2;
    let (w0, spring0) = arches[0];
    if spring0 > y + 2.5 {
        let n = ((spring0 - y) / typical).round().max(1.0) as usize;
        let lv2: Vec<f64> = (0..=n)
            .map(|i| y + (spring0 - y) * i as f64 / n as f64)
            .collect();
        let tier = Tier {
            outline: notched(c, DVec2::splat(w0 - 0.3), 1.0),
            floors: [0, n],
        };
        let st = move |_: usize, _: usize, _: &Tier| {
            Floor::Bays(Bays {
                spandrel_tint: 1.0,
                ..window
            })
        };
        lay_tiers(&mut m, &mut kit, &[tier], &lv2, &st, Stuff::Stainless);
    }
    for (k, &(w, spring)) in arches.iter().enumerate() {
        let base = if k == 0 {
            first_spring
        } else {
            arches[k - 1].1
        };
        let at = DVec3::new(c.x, 0.0, c.y);
        m.once(cross_vault(w, base, spring, at, 32), Stuff::Stainless);
        // a raised stainless rib round each arch, on all four gables
        for face in 0..4 {
            let turn = DMat3::from_rotation_y(FRAC_PI_2 * face as f64);
            let path: Vec<DVec3> = (0..=40)
                .map(|i| {
                    let a = PI * f64::from(i) / 40.0;
                    at + turn * DVec3::new(w + 0.06, spring + w * a.sin(), -w * a.cos())
                })
                .collect();
            m.once(crate::building_trim::tube(&path, 0.13, 8), Stuff::Stainless);
        }
        // the arch below stands in front and hides the lower part of this gable
        let prev = if k > 0 { Some(arches[k - 1]) } else { None };
        for face in 0..4 {
            let yaw = FRAC_PI_2 * face as f64;
            let g = sunburst(w, spring, prev, at, yaw);
            crown_windows += g.1;
            if let Some(g) = g.0 {
                // plain dark panes, without rooms behind them
                let t = m.tint;
                m.tint = 5.0;
                m.once(g, Stuff::Glass);
                m.tint = t;
            }
        }
    }

    // ---- the needle
    let (needle_base, w0) = (s.roof - 2.0, 8.0 * FT * 0.5);
    let len = s.tip - needle_base;
    let mut prof = vec![DVec2::new(w0, needle_base)];
    for (t, r) in [
        (0.08, 1.0),
        (0.085, 1.12),
        (0.10, 1.12),
        (0.105, 0.95),
        (0.32, 0.72),
        (0.325, 0.82),
        (0.335, 0.82),
        (0.34, 0.68),
        (0.62, 0.42),
        (0.625, 0.5),
        (0.635, 0.5),
        (0.64, 0.38),
        (0.98, 0.04),
        (1.0, 0.0),
    ] {
        prof.push(DVec2::new(w0 * r, needle_base + len * t));
    }
    m.once(
        square_lathe(&prof, DVec3::new(c.x, 0.0, c.y), 0.18),
        Stuff::Stainless,
    );

    let (lo, hi) = m.bounds().unwrap_or_default();
    let _ = lo;
    tower.windows = kit.windows_laid;
    // floors 65 to 77 are inside the crown
    tower.floors = s.floors;
    tower.top_floor = lv[s.floors - 1];
    Ok((
        m,
        ChryslerFacts {
            tower,
            crown_windows,
            tip: hi.y,
            roof: arches.last().map(|a| a.0 + a.1).unwrap_or(0.0),
        },
    ))
}

/// Triangular windows radiating from the centre of one arch face, where the lower arch in front
/// does not hide it. Returns the panes as one mesh and how many there are.
fn sunburst(
    w: f64,
    spring: f64,
    prev: Option<(f64, f64)>,
    at: DVec3,
    yaw: f64,
) -> (Option<crate::building_pieces::PieceMesh>, usize) {
    let mut mm = Mesher::default();
    let turn = DMat3::from_rotation_y(yaw);
    // a point on the +x gable at (across u, height v), just in front of it
    let on = |u: f64, v: f64| -> (DVec3, DVec3) {
        (at + turn * DVec3::new(w + 0.03, v, u), turn * DVec3::X)
    };
    let count = ((PI * w) / 2.3).round().max(5.0) as usize;
    let mut made = 0;
    for i in 0..count {
        let a0 = PI * (i as f64 + 0.14) / count as f64;
        let a1 = PI * (i as f64 + 0.86) / count as f64;
        let am = (a0 + a1) * 0.5;
        // inner edge: where the arch in front stops hiding the gable, or a third of the way in
        let inner = match prev {
            Some((w2, s2)) => {
                let d = s2 - spring;
                let st = am.sin();
                let q = d * d * st * st - d * d + w2 * w2;
                if q < 0.0 { 0.0 } else { d * st + q.sqrt() }
            }
            None => w * 0.35,
        };
        let (r0, r1) = (inner + 0.45, w - 0.35);
        if r1 - r0 < 1.0 {
            continue;
        }
        // apex inward, two corners outward
        let pt = |r: f64, a: f64| {
            let u = r * a.cos();
            let v = spring + r * a.sin();
            on(u, v)
        };
        let (pa, na) = pt(r0, am);
        let (pb, nb) = pt(r1, a0);
        let (pc, nc) = pt(r1, a1);
        let ia = mm.v(pa, na, DVec2::ZERO, 0.0);
        let ib = mm.v(pb, nb, DVec2::X, 0.0);
        let ic = mm.v(pc, nc, DVec2::Y, 0.0);
        mm.tri([ia, ib, ic]);
        made += 1;
    }
    if made == 0 {
        (None, 0)
    } else {
        (Some(mm.done()), made)
    }
}

/// A three-storey doorway: a granite surround standing proud of the wall with a stepped head,
/// a stainless screen and dark glass set back in it.
fn entrance(m: &mut BuildingModel, kit: &mut Kit, f: &EdgeFrame, centre: f64, top: f64) {
    let w = 8.4_f64.min(f.len * 0.3);
    let (u0, u1) = (centre - w * 0.5, centre + w * 0.5);
    let old = m.tint;
    m.tint = 1.0;
    kit.slab_in(
        m,
        f,
        [u0 - 1.3, u0],
        [0.0, top + 1.2],
        [-0.2, 0.55],
        Stuff::Granite,
    );
    kit.slab_in(
        m,
        f,
        [u1, u1 + 1.3],
        [0.0, top + 1.2],
        [-0.2, 0.55],
        Stuff::Granite,
    );
    // stepped head, three steps
    for k in 0..3 {
        let k = k as f64;
        kit.slab_in(
            m,
            f,
            [u0 - 1.3 + k * 1.0, u1 + 1.3 - k * 1.0],
            [top + k * 0.9, top + (k + 1.0) * 0.9],
            [-0.2, 0.55 - k * 0.08],
            Stuff::Granite,
        );
    }
    m.tint = 0.0;
    kit.slab_in(m, f, [u0, u1], [0.0, top], [-0.6, -0.12], Stuff::Dark);
    // stainless mullions and transoms
    let cols = 6;
    for i in 0..=cols {
        let u = u0 + w * i as f64 / cols as f64;
        kit.slab_in(
            m,
            f,
            [u - 0.05, u + 0.05],
            [0.0, top],
            [-0.12, 0.0],
            Stuff::Stainless,
        );
    }
    for y in [2.6, top * 0.62, top - 0.15] {
        kit.slab_in(
            m,
            f,
            [u0, u1],
            [y - 0.07, y + 0.07],
            [-0.12, 0.02],
            Stuff::Stainless,
        );
    }
    let (wp, gp) = kit.window(m, w / cols as f64 - 0.1, top - 2.8, 1, 3, Stuff::Stainless);
    for i in 0..cols {
        let u = u0 + w * (i as f64 + 0.5) / cols as f64;
        put(m, wp, f.at(u, 2.7, -0.1), f.window_turn());
        put(m, gp, f.at(u, 2.7, -0.1), f.window_turn());
    }
    m.tint = old;
}

/// A hubcap: a disc with a raised boss and rings, facing +z.
fn hubcap_mesh(r: f64) -> crate::building_pieces::PieceMesh {
    let prof = [
        DVec2::new(0.0, 0.16 * r),
        DVec2::new(0.22 * r, 0.15 * r),
        DVec2::new(0.30 * r, 0.10 * r),
        DVec2::new(0.55 * r, 0.09 * r),
        DVec2::new(0.62 * r, 0.12 * r),
        DVec2::new(0.70 * r, 0.06 * r),
        DVec2::new(r, 0.04 * r),
        DVec2::new(r, 0.0),
    ];
    // lathe turns about y and lists bottom to top on the outside; flip so it faces +z
    let prof: Vec<DVec2> = prof.iter().rev().map(|p| DVec2::new(p.x, p.y)).collect();
    let mut m = lathe(&prof, DVec3::ZERO, 24);
    for v in &mut m.vertices {
        let [x, y, z] = v.pos;
        v.pos = [x, z, y];
        let [nx, ny, nz] = v.normal;
        v.normal = [nx, nz, ny];
    }
    m
}

/// A winged radiator cap after the 1929 car's, set on a corner and looking out along +x.
fn radiator_cap_mesh() -> crate::building_pieces::PieceMesh {
    let mut mm = Mesher::default();
    // the cap: a round dome on a neck
    let prof: Vec<DVec2> = (0..=10)
        .map(|i| {
            let a = FRAC_PI_2 * f64::from(i) / 10.0;
            DVec2::new(0.9 * a.cos().max(0.0) + 0.02, 1.8 + 0.9 * a.sin())
        })
        .collect();
    let mut base = vec![
        DVec2::new(0.6, 0.0),
        DVec2::new(0.6, 1.2),
        DVec2::new(0.92, 1.8),
    ];
    base.extend(prof);
    let mut m = lathe(&base, DVec3::ZERO, 20);
    // two wings swept back and up, each a thin feathered blade
    for side in [-1.0, 1.0] {
        for k in 0..4 {
            let k = f64::from(k);
            let y = 1.9 + k * 0.32;
            let root = DVec3::new(0.2, y, 0.0);
            let tip = DVec3::new(-1.6 - k * 0.25, y + 0.9 - k * 0.15, side * (2.4 - k * 0.35));
            let mid = DVec3::new(0.6, y + 0.05, side * (0.9 - k * 0.1));
            let th = DVec3::Y * 0.09;
            mm.prism(&[root, mid, tip], th);
        }
    }
    crate::building_trim::join(&mut m, &mm.done());
    m
}

/// A stylised eagle head and neck leaning out over the street along +x.
fn eagle_mesh() -> crate::building_pieces::PieceMesh {
    let mut mm = Mesher::default();
    // the neck: a box swept out and up in five steps, getting thinner
    let mut prev: Option<[DVec3; 4]> = None;
    for i in 0..=5 {
        let t = f64::from(i) / 5.0;
        let x = 3.6 * t;
        let y = 0.4 + 1.3 * t * t;
        let (hw, hh) = (0.75 - 0.32 * t, 0.85 - 0.30 * t);
        let ring = [
            DVec3::new(x, y - hh, -hw),
            DVec3::new(x, y - hh, hw),
            DVec3::new(x, y + hh, hw),
            DVec3::new(x, y + hh, -hw),
        ];
        if let Some(p) = prev {
            for k in 0..4 {
                let j = (k + 1) % 4;
                mm.face(&[p[k], p[j], ring[j], ring[k]], 0.3);
            }
        } else {
            mm.face(&[ring[3], ring[2], ring[1], ring[0]], 0.3);
        }
        prev = Some(ring);
    }
    let p = prev.unwrap_or_default();
    mm.face(&[p[0], p[1], p[2], p[3]], 0.3);
    // the beak: a hooked wedge
    let b0 = DVec3::new(3.5, 1.45, 0.0);
    let beak = [
        DVec3::new(3.6, 2.05, -0.28),
        DVec3::new(3.6, 2.05, 0.28),
        DVec3::new(4.6, 1.75, 0.0),
        DVec3::new(4.75, 1.3, 0.0),
    ];
    mm.face(&[beak[0], beak[2], beak[1]], 0.3);
    mm.face(&[beak[1], beak[2], beak[3]], 0.3);
    mm.face(&[beak[0], beak[3], beak[2]], 0.3);
    mm.face(&[beak[0], beak[1], b0], 0.3);
    mm.face(&[beak[1], beak[3], b0], 0.3);
    mm.face(&[beak[0], b0, beak[3]], 0.3);
    // ruffled feathers down the neck: fins on both sides
    for k in 0..6 {
        let x = 0.4 + 0.5 * f64::from(k);
        let y = 0.4 + 1.3 * (x / 3.6) * (x / 3.6);
        for side in [-1.0, 1.0] {
            let z = side * (0.78 - 0.3 * x / 3.6);
            mm.prism(
                &[
                    DVec3::new(x, y - 0.7, z),
                    DVec3::new(x + 0.42, y - 0.5, z + side * 0.12),
                    DVec3::new(x + 0.05, y + 0.5, z),
                ],
                DVec3::new(0.0, 0.0, side * 0.06),
            );
        }
    }
    let mut m = mm.done();
    crate::building_trim::join(
        &mut m,
        &soft_box(DVec3::new(-0.6, 0.0, -0.9), DVec3::new(0.6, 0.5, 0.9), 0.04),
    );
    m
}

/// The building on its own: for the landmark list.
pub fn chrysler_building() -> Result<BuildingModel, SkylineError> {
    chrysler(&ChryslerSpec::default()).map(|r| r.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chrysler_meets_published_measures() {
        let (m, f) = chrysler(&ChryslerSpec::default()).unwrap();
        // Wikipedia "Chrysler Building": 1,046 ft tip, 925 ft roof, 899 ft top floor, 77 floors
        assert!((f.tip / (1046.0 * FT) - 1.0).abs() < 0.02, "tip {}", f.tip);
        assert!(
            (f.roof / (925.0 * FT) - 1.0).abs() < 0.02,
            "roof {}",
            f.roof
        );
        assert!(
            (f.tower.top_floor / (899.0 * FT) - 1.0).abs() < 0.02,
            "{}",
            f.tower.top_floor
        );
        assert_eq!(f.tower.floors, 77);
        // 3,862 windows in all
        let all = f.tower.windows + f.crown_windows;
        assert!((all as f64 / 3862.0 - 1.0).abs() < 0.05, "{all} windows");
        assert!(m.pieces.len() <= 40_000, "{} pieces", m.pieces.len());
        let (lo, hi) = m.bounds().unwrap();
        assert!(hi.x - lo.x < 64.0 && hi.z - lo.z < 64.0, "{lo} {hi}");
    }

    #[test]
    fn chrysler_builds_at_other_sizes_and_repeats() {
        for k in [0.6, 1.4] {
            let s = ChryslerSpec {
                lexington: 201.0 * FT * k,
                on_42nd: 167.0 * FT * k,
                on_43rd: 205.0 * FT * k,
                shaft_half: 14.75 * k,
                ..Default::default()
            };
            let (m, f) = chrysler(&s).unwrap();
            assert!(m.pieces.len() > 1000);
            assert!(f.tower.windows > 1000);
        }
        let a = chrysler(&ChryslerSpec::default()).unwrap().0;
        let b = chrysler(&ChryslerSpec::default()).unwrap().0;
        assert_eq!(a.pieces, b.pieces);
        assert!(
            chrysler(&ChryslerSpec {
                bay: 0.0,
                ..Default::default()
            })
            .is_err()
        );
    }

    #[test]
    fn crown_has_seven_arches_of_windows() {
        let (_, f) = chrysler(&ChryslerSpec::default()).unwrap();
        assert!(f.crown_windows >= 7 * 4 * 2, "{}", f.crown_windows);
    }
}
