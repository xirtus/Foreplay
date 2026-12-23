// SPDX-License-Identifier: MPL-2.0
//! The Seagram Building, New York, 1958 (`foreplay-polyamour::skyline_seagram`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published measures used (Wikipedia, "Seagram Building"): a lot of 295 ft on 52nd Street,
//! 200 ft on Park Avenue and 302 ft on 53rd Street, falling about 8 ft to the east; a 38-storey
//! slab of 95 by 145 ft, about 515 ft tall, set 90 ft back from Park Avenue, with no setbacks and
//! a triple-height mechanical storey behind a louvred screen on top; columns 27.75 ft apart, each
//! bay five windows wide; vertical bronze I-beam mullions of 4.5 by 6 in, Muntz-metal spandrels,
//! pinkish-grey glass from floor to ceiling; a narrow "spine" along the east end clad in serpentine
//! marble; two-storey bronze-clad columns 3 ft square and 24 ft tall carrying the overhang; a
//! ten-storey "bustle" of 90 by 85 ft and lower wings east of the slab; a pink granite plaza of 90
//! by 150 ft, raised three steps above Park Avenue, with two pools of 46 by 70 ft surrounded by
//! marble benches, planting beds east of them, and green marble parapets 3.75 ft wide and 180 ft
//! long along the side streets.
//!
//! Estimated (not published): storey heights (lobby 24 ft from the column height), the spine and
//! wing sizes, the window band heights.
//!
//! Park Avenue is towards -x, 52nd Street towards +z, 53rd Street towards -z. The plaza's Park
//! Avenue edge is at x = 0.

use crate::building_model::{BuildingModel, Stuff};
use crate::skyline_chrysler::SkylineError;
use crate::skyline_kit::*;
use bevy_math::{DVec2, DVec3};

#[derive(Clone, Debug, PartialEq)]
pub struct SeagramSpec {
    /// Office floors in the slab: 38.
    pub floors: usize,
    /// Height of the slab, mechanical storey included: 515 ft.
    pub height: f64,
    /// Slab: 145 ft along Park Avenue, 95 ft deep.
    pub slab_long: f64,
    pub slab_deep: f64,
    /// Set back from Park Avenue: 90 ft.
    pub setback: f64,
    /// Column spacing: 27.75 ft, five windows to a bay.
    pub column_bay: f64,
    pub windows_per_bay: usize,
    /// Lot: 200 ft on Park Avenue, 295 ft deep.
    pub lot_park: f64,
    pub lot_deep: f64,
    /// Lobby (column) height: 24 ft.
    pub lobby: f64,
}

impl Default for SeagramSpec {
    fn default() -> Self {
        Self {
            floors: 38,
            height: 515.0 * FT,
            slab_long: 145.0 * FT,
            slab_deep: 95.0 * FT,
            setback: 90.0 * FT,
            column_bay: 27.75 * FT,
            windows_per_bay: 5,
            lot_park: 200.0 * FT,
            lot_deep: 295.0 * FT,
            lobby: 24.0 * FT,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeagramFacts {
    pub floors: usize,
    pub height: f64,
    pub slab: DVec2,
    pub setback: f64,
    pub panes: usize,
    pub mullions: usize,
    pub pools: Vec<DVec2>,
}

fn positive(what: &'static str, v: f64) -> Result<(), SkylineError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(SkylineError::BadSize(what))
    }
}

/// A curtain wall round `outline`: on every floor between `levels[f0]` and `levels[f1]`, glass
/// from a spandrel band up to the next one; bronze I-beam mullions in one piece from bottom to top
/// at every `module`, a heavier one at every `per_column`-th. Glass is tinted `glass_tint`, the
/// spandrels `Bronze` tinted 2 (Muntz metal), mullions `Bronze` tinted 1. Returns panes and
/// mullions.
#[allow(clippy::too_many_arguments)]
pub fn curtain_wall(
    m: &mut BuildingModel,
    kit: &mut Kit,
    outline: &[DVec2],
    levels: &[f64],
    f0: usize,
    f1: usize,
    module: f64,
    per_column: usize,
    glass: Stuff,
    glass_tint: f32,
) -> (usize, usize) {
    let n = outline.len();
    let (y_bot, y_top) = (levels[f0], levels[f1]);
    let mut panes = 0;
    let mut mullions = 0;
    let t0 = m.tint;
    for e in 0..n {
        let fr = EdgeFrame::new(outline[e], outline[(e + 1) % n]);
        let count = (fr.len / module).round().max(1.0) as usize;
        let w = fr.len / count as f64;
        for f in f0..f1 {
            let (y0, y1) = (levels[f], levels[f + 1]);
            m.storey = f as u16;
            // Muntz-metal spandrel over the slab edge and the sill
            m.tint = 2.0;
            kit.slab_in(
                m,
                &fr,
                [0.0, fr.len],
                [y0 - 0.12, y0 + 0.72],
                [-0.12, -0.04],
                Stuff::Bronze,
            );
            m.tint = glass_tint;
            for i in 0..count {
                let u = w * i as f64;
                kit.slab_in(
                    m,
                    &fr,
                    [u + 0.02, u + w - 0.02],
                    [y0 + 0.72, y1 - 0.12],
                    [-0.08, -0.06],
                    glass,
                );
                panes += 1;
            }
        }
        // the bronze I-beams, one length a storey, fixed at each slab edge
        m.tint = 1.0;
        for i in 0..count {
            let u = w * i as f64;
            let heavy = i % per_column == 0;
            let (web, depth) = if heavy { (0.05, 0.24) } else { (0.03, 0.15) };
            for f in f0..f1 {
                m.storey = f as u16;
                let ya = if f == f0 { y_bot } else { levels[f] } - 0.12;
                let yb = if f + 1 == f1 {
                    y_top
                } else {
                    levels[f + 1] - 0.12
                };
                kit.slab_in(
                    m,
                    &fr,
                    [u - web * 0.5, u + web * 0.5],
                    [ya, yb],
                    [-0.04, depth - 0.04],
                    Stuff::Bronze,
                );
                kit.slab_in(
                    m,
                    &fr,
                    [u - 0.057, u + 0.057],
                    [ya, yb],
                    [depth - 0.06, depth - 0.04],
                    Stuff::Bronze,
                );
            }
            mullions += 1;
        }
    }
    m.tint = t0;
    (panes, mullions)
}

/// The granite ground storey of the low blocks: a wall round the outline on a plinth that
/// meets the falling ground, both hung on the frame.
fn granite_base(m: &mut BuildingModel, kit: &mut Kit, outline: &[DVec2], top: f64) {
    let n = outline.len();
    m.tint = 1.0;
    for e in 0..n {
        let fr = EdgeFrame::new(outline[e], outline[(e + 1) % n]);
        kit.slab_in(
            m,
            &fr,
            [0.0, fr.len],
            [-3.2, top],
            [-0.4, 0.0],
            Stuff::Granite,
        );
    }
    m.tint = 0.0;
}

pub fn seagram(s: &SeagramSpec) -> Result<(BuildingModel, SeagramFacts), SkylineError> {
    for (w, v) in [
        ("height", s.height),
        ("slab_long", s.slab_long),
        ("slab_deep", s.slab_deep),
        ("setback", s.setback),
        ("column_bay", s.column_bay),
        ("lot_park", s.lot_park),
        ("lot_deep", s.lot_deep),
        ("lobby", s.lobby),
    ] {
        positive(w, v)?;
    }
    if s.floors < 5 || s.windows_per_bay == 0 {
        return Err(SkylineError::TooSmall("floors"));
    }
    if s.setback + s.slab_deep >= s.lot_deep || s.slab_long > s.lot_park {
        return Err(SkylineError::TooSmall("lot"));
    }
    // the frame bears; skin, plaza and ornament do not
    let mut m = BuildingModel::default();
    let mut kit = Kit::default();
    // steel frame on the published 27 ft 9 in column lines, concrete floors and a concrete core
    // round the lifts (estimated: three bays by one in the middle of the slab)
    let frame = Frame {
        column: Stuff::Steel,
        beam: Stuff::Steel,
        slab: Stuff::Concrete,
        core: Stuff::Concrete,
        core_bears: true,
        grid: DVec2::splat(s.column_bay),
        origin: DVec2::new(s.setback, -s.slab_long * 0.5),
        core_share: DVec2::new(0.35, 0.6),
        column_min: 0.35,
        column_max: 0.8,
        slab_thick: 0.25,
    };
    let module = s.column_bay / s.windows_per_bay as f64;
    // storeys: lobby, offices, then a triple-height mechanical storey
    let mech = 3.0 * 3.9;
    let typical = (s.height - s.lobby - mech) / (s.floors - 1) as f64;
    let mut lv: Vec<f64> = vec![0.0, s.lobby];
    for i in 1..s.floors {
        lv.push(s.lobby + typical * i as f64);
    }
    lv.push(s.height);
    let top_office = s.floors;
    let (x0, x1) = (s.setback, s.setback + s.slab_deep);
    let hz = s.slab_long * 0.5;
    let slab = rect(
        DVec2::new((x0 + x1) * 0.5, 0.0),
        DVec2::new(s.slab_deep * 0.5, hz),
    );

    // ---- plaza: pink granite, raised three steps over Park Avenue, on a podium that meets the
    // falling ground to the east
    let (lot_hz, lot_x1) = (s.lot_park * 0.5, s.lot_deep);
    let plaza_hz = 75.0 * FT * (s.lot_park / (200.0 * FT));
    let (pw, pl) = (46.0 * FT, 70.0 * FT);
    m.tint = 2.0;
    m.block(
        DVec3::new(0.0, -3.2, -plaza_hz),
        DVec3::new(x1, -0.7, plaza_hz),
        0.0,
        Stuff::Granite,
    );
    // the paving round the two pools
    let (px0, px1) = (1.6, 1.6 + pl);
    let (zi, zo) = (plaza_hz - 1.6 - pw, plaza_hz - 1.6);
    for (a, b) in [
        ((0.0, -zi), (x1, zi)),
        ((0.0, zo), (x1, plaza_hz)),
        ((0.0, -plaza_hz), (x1, -zo)),
        ((0.0, zi), (px0, zo)),
        ((0.0, -zo), (px0, -zi)),
        ((px1, zi), (x1, zo)),
        ((px1, -zo), (x1, -zi)),
    ] {
        m.block(
            DVec3::new(a.0, -0.7, a.1),
            DVec3::new(b.0, 0.0, b.1),
            0.01,
            Stuff::Granite,
        );
    }
    for k in 0..3 {
        let d = 0.42 * (k + 1) as f64;
        m.block(
            DVec3::new(-d, -3.2, -plaza_hz * 0.36),
            DVec3::new(-d + 0.42, -0.16 * k as f64, plaza_hz * 0.36),
            0.01,
            Stuff::Granite,
        );
    }
    // pools 46 by 70 ft at the north-west and south-west corners, ringed by marble benches
    let mut pools = Vec::new();
    for side in [-1.0, 1.0] {
        let zc = side * (plaza_hz - 1.6 - pw * 0.5);
        let xc = 1.6 + pl * 0.5;
        pools.push(DVec2::new(pl, pw));
        m.tint = 0.0;
        // a dark lining, so the water reads deep
        m.block(
            DVec3::new(xc - pl * 0.5, -0.72, zc - pw * 0.5),
            DVec3::new(xc + pl * 0.5, -0.68, zc + pw * 0.5),
            0.0,
            Stuff::Slate,
        );
        m.block(
            DVec3::new(xc - pl * 0.5, -0.7, zc - pw * 0.5),
            DVec3::new(xc + pl * 0.5, -0.1, zc + pw * 0.5),
            0.0,
            Stuff::Water,
        );
        // the bench round the pool
        m.tint = 4.0;
        let b = 0.6;
        for (lo, hi) in [
            (
                DVec3::new(xc - pl * 0.5 - b, -0.4, zc - pw * 0.5 - b),
                DVec3::new(xc + pl * 0.5 + b, 0.45, zc - pw * 0.5),
            ),
            (
                DVec3::new(xc - pl * 0.5 - b, -0.4, zc + pw * 0.5),
                DVec3::new(xc + pl * 0.5 + b, 0.45, zc + pw * 0.5 + b),
            ),
            (
                DVec3::new(xc - pl * 0.5 - b, -0.4, zc - pw * 0.5),
                DVec3::new(xc - pl * 0.5, 0.45, zc + pw * 0.5),
            ),
            (
                DVec3::new(xc + pl * 0.5, -0.4, zc - pw * 0.5),
                DVec3::new(xc + pl * 0.5 + b, 0.45, zc + pw * 0.5),
            ),
        ] {
            m.block(lo, hi, 0.03, Stuff::Marble);
        }
        // three planting beds east of the pool
        for k in 0..3 {
            let z = zc + (k as f64 - 1.0) * pw * 0.32;
            m.block(
                DVec3::new(xc + pl * 0.5 + 2.2, 0.0, z - 1.6),
                DVec3::new(xc + pl * 0.5 + 5.4, 0.5, z + 1.6),
                0.03,
                Stuff::Marble,
            );
            m.tint = 0.0;
            m.block(
                DVec3::new(xc + pl * 0.5 + 2.45, 0.5, z - 1.35),
                DVec3::new(xc + pl * 0.5 + 5.15, 0.56, z + 1.35),
                0.0,
                Stuff::Earth,
            );
            m.tint = 4.0;
        }
        // green marble parapet along the side street, 3.75 by 180 ft
        let pz = side * (plaza_hz + 0.57);
        m.tint = 3.0;
        m.block(
            DVec3::new(0.0, -3.2, pz - 0.57),
            DVec3::new(180.0 * FT, 0.5, pz + 0.57),
            0.03,
            Stuff::Marble,
        );
    }

    // ---- the lobby: glass walls set in behind the bronze-clad columns of the overhang
    let inset = s.column_bay * 0.5;
    let lobby = rect(
        DVec2::new((x0 + inset + x1) * 0.5, 0.0),
        DVec2::new((s.slab_deep - inset) * 0.5, hz - inset),
    );
    curtain_wall(
        &mut m,
        &mut kit,
        &lobby,
        &lv,
        0,
        1,
        module * 2.0,
        1,
        Stuff::Glass,
        5.0,
    );
    m.tint = 1.0;
    let cols_z = (s.slab_long / s.column_bay).round() as usize;
    let cols_x = (s.slab_deep / s.column_bay).round() as usize;
    let col = 1.5 * FT;
    for i in 0..=cols_z {
        let z = -hz + s.slab_long * i as f64 / cols_z as f64;
        for j in 0..=cols_x {
            let x = x0 + s.slab_deep * j as f64 / cols_x as f64;
            // perimeter columns only on the three overhanging sides
            let edge = i == 0 || i == cols_z || j == 0;
            if edge && j < cols_x {
                let (cx, cz) = (x + col * 1.2, z - z.signum() * col * 1.2);
                m.block(
                    DVec3::new(cx - col, 0.0, cz - col),
                    DVec3::new(cx + col, s.lobby, cz + col),
                    0.02,
                    Stuff::Bronze,
                );
            }
        }
    }
    // the ceiling of the arcade and the Muntz-metal marquee over the Park Avenue entrance
    m.tint = 0.0;
    m.block(
        DVec3::new(x0, s.lobby - 0.4, -hz),
        DVec3::new(x1, s.lobby, hz),
        0.0,
        Stuff::Plaster,
    );
    m.tint = 2.0;
    m.block(
        DVec3::new(x0 + inset - 2.2, s.lobby - 1.4, -9.0),
        DVec3::new(x0 + inset, s.lobby - 1.0, 9.0),
        0.02,
        Stuff::Bronze,
    );

    // ---- the slab: curtain wall up to the mechanical storey, then the louvred screen
    let (panes, mullions) = curtain_wall(
        &mut m,
        &mut kit,
        &slab,
        &lv,
        1,
        top_office,
        module,
        s.windows_per_bay,
        Stuff::Glass,
        7.0,
    );
    let ns = slab.len();
    m.tint = 1.0;
    for e in 0..ns {
        let fr = EdgeFrame::new(slab[e], slab[(e + 1) % ns]);
        let (y0, y1) = (lv[top_office], s.height);
        let slats = ((y1 - y0 - 0.6) / 0.32) as usize;
        for k in 0..slats {
            let y = y0 + 0.3 + 0.32 * k as f64;
            kit.slab_in(
                &mut m,
                &fr,
                [0.0, fr.len],
                [y, y + 0.12],
                [-0.3, 0.02],
                Stuff::Bronze,
            );
        }
        // mullions carry on over the screen
        let count = (fr.len / module).round().max(1.0) as usize;
        for i in 0..=count {
            let u = fr.len * i as f64 / count as f64;
            kit.slab_in(
                &mut m,
                &fr,
                [u - 0.03, u + 0.03],
                [y0, y1],
                [-0.04, 0.11],
                Stuff::Bronze,
            );
        }
    }
    // the frame inside: columns, beams, floors one a bay, the core
    m.tint = 0.0;
    let tower = [Tier {
        outline: slab.clone(),
        floors: [0, lv.len() - 1],
    }];
    for f in 0..lv.len() - 1 {
        note_storey(&mut m, f, &slab, lv[f], lv[f + 1] - lv[f]);
    }
    lay_frame(&mut m, &mut kit, &frame, &tower, 0, &lv);

    // ---- the spine: serpentine marble between the mullions, full height, on the east end
    let spine = rect(
        DVec2::new(x1 + 1.6, 0.0),
        DVec2::new(1.6, s.column_bay * 0.5),
    );
    // in slabs of marble a storey high, set on each floor
    let fr = EdgeFrame::new(spine[1], spine[2]);
    for f in 0..lv.len() - 1 {
        m.storey = f as u16;
        m.tint = 3.0;
        m.once(floor_plate(&spine, lv[f], lv[f + 1], 0.0), Stuff::Marble);
        if f == 0 {
            continue;
        }
        m.tint = 1.0;
        for i in 0..=s.windows_per_bay {
            let u = fr.len * i as f64 / s.windows_per_bay as f64;
            kit.slab_in(
                &mut m,
                &fr,
                [u - 0.03, u + 0.03],
                [lv[f], lv[f + 1]],
                [-0.04, 0.12],
                Stuff::Bronze,
            );
        }
    }

    // ---- the bustle (ten storeys) and the low wings to the east, faced the same way
    let bx0 = x1 + 3.2;
    let bustle_deep = (85.0 * FT).min(lot_x1 - bx0 - 1.0);
    let bustle_hz = 45.0 * FT * (s.lot_park / (200.0 * FT));
    let bustle = rect(
        DVec2::new(bx0 + bustle_deep * 0.5, 0.0),
        DVec2::new(bustle_deep * 0.5, bustle_hz),
    );
    let lv_low: Vec<f64> = (0..=10)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                5.4 + 3.9 * (i - 1) as f64
            }
        })
        .collect();
    let (p2, m2) = curtain_wall(
        &mut m,
        &mut kit,
        &bustle,
        &lv_low,
        1,
        10,
        module,
        s.windows_per_bay,
        Stuff::Glass,
        7.0,
    );
    m.tint = 0.0;
    m.storey = 0;
    granite_base(&mut m, &mut kit, &bustle, lv_low[1]);
    let low = Frame {
        core_share: DVec2::new(0.3, 0.3),
        column_max: 0.5,
        ..frame
    };
    let tb = [Tier {
        outline: bustle.clone(),
        floors: [0, 10],
    }];
    for f in 0..10 {
        note_storey(&mut m, f, &bustle, lv_low[f], lv_low[f + 1] - lv_low[f]);
    }
    lay_frame(&mut m, &mut kit, &low, &tb, 0, &lv_low);
    let mut panes = panes + p2;
    let mut mullions = mullions + m2;
    for side in [-1.0, 1.0] {
        let z0 = side * (bustle_hz + 0.2);
        let z1 = side * (lot_hz - 0.3);
        let (za, zb) = (z0.min(z1), z0.max(z1));
        let wing = rect(
            DVec2::new((x1 + 3.2 + lot_x1) * 0.5, (za + zb) * 0.5),
            DVec2::new((lot_x1 - x1 - 3.2) * 0.5, (zb - za) * 0.5),
        );
        let (p3, m3) = curtain_wall(
            &mut m,
            &mut kit,
            &wing,
            &lv_low,
            1,
            4,
            module,
            s.windows_per_bay,
            Stuff::Glass,
            7.0,
        );
        panes += p3;
        mullions += m3;
        m.tint = 1.0;
        m.storey = 0;
        granite_base(&mut m, &mut kit, &wing, lv_low[1]);
        m.tint = 0.0;
        let tw = [Tier {
            outline: wing.clone(),
            floors: [0, 4],
        }];
        lay_frame(&mut m, &mut kit, &low, &tw, 0, &lv_low);
    }

    let (lo, hi) = m.bounds().unwrap_or_default();
    let _ = lo;
    Ok((
        m,
        SeagramFacts {
            floors: s.floors,
            height: hi.y,
            slab: DVec2::new(s.slab_long, s.slab_deep),
            setback: x0,
            panes,
            mullions,
            pools,
        },
    ))
}

/// The Seagram Building as built.
pub fn seagram_building() -> Result<BuildingModel, SkylineError> {
    Ok(seagram(&SeagramSpec::default())?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seagram_meets_published_measures() {
        let (m, f) = seagram(&SeagramSpec::default()).unwrap();
        // Wikipedia "Seagram Building": about 515 ft, 38 storeys, slab 95 by 145 ft, 90 ft back
        assert!((f.height / (515.0 * FT) - 1.0).abs() < 0.02, "{}", f.height);
        assert_eq!(f.floors, 38);
        assert!((f.setback / (90.0 * FT) - 1.0).abs() < 0.02);
        for p in &f.pools {
            assert!(
                (p.x / (70.0 * FT) - 1.0).abs() < 0.02 && (p.y / (46.0 * FT) - 1.0).abs() < 0.02
            );
        }
        // demolish-anything: up to 60,000 pieces, 20,000 bearing; the frame bears, the skin hangs
        let bearing = m.pieces.iter().filter(|p| p.bears).count();
        assert!(m.pieces.len() <= 60_000, "{} pieces", m.pieces.len());
        assert!(bearing <= 20_000 && bearing > 3_000, "{bearing} bearing");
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
        let (lo, hi) = m.bounds().unwrap();
        assert!(
            ((hi.x - lo.x) / (295.0 * FT) - 1.0).abs() < 0.03,
            "{lo} {hi}"
        );
        // five windows to every 27.75 ft bay
        assert!(f.panes > 3_500, "{}", f.panes);
    }

    #[test]
    fn seagram_builds_at_other_sizes_and_repeats() {
        for k in [0.6, 1.4] {
            let s = SeagramSpec {
                slab_long: 145.0 * FT * k,
                slab_deep: 95.0 * FT * k,
                setback: 90.0 * FT * k,
                lot_park: 200.0 * FT * k,
                lot_deep: 295.0 * FT * k,
                ..Default::default()
            };
            let (m, f) = seagram(&s).unwrap();
            assert!(m.pieces.len() > 1000);
            assert!(f.panes > 1000);
        }
        let a = seagram(&SeagramSpec::default()).unwrap().0;
        let b = seagram(&SeagramSpec::default()).unwrap().0;
        assert_eq!(a.pieces, b.pieces);
        assert!(
            seagram(&SeagramSpec {
                setback: 0.0,
                ..Default::default()
            })
            .is_err()
        );
    }
}
