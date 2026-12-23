// SPDX-License-Identifier: MPL-2.0
//! The San Francisco Museum of Modern Art: the 1995 building on Third Street and the 2016
//! addition behind it (`foreplay-polyamour::skyline_sfmoma`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published facts used (Wikipedia, "San Francisco Museum of Modern Art"; Architectural Record on
//! the 2016 addition): the 1995 building is five storeys of stepped-back blocks in nearly windowless,
//! striated red brick round a central cylinder of black and white striped stone, sliced on the bias
//! and topped by an elliptical skylight 130 ft high; the addition rises 200 ft behind it, a
//! ten-storey rippled screen of over 700 white panels of glass-fibre reinforced polymer with
//! silica crystals in their face, bowed outward and turned away from Third Street; the ground
//! floor gallery on Howard Street has 25 ft glass walls.
//!
//! Estimated from photographs (not published): the plan sizes of both buildings, the heights of
//! the steps, the cylinder's diameter and the slope of its cut, stripe and ripple sizes.
//!
//! Third Street is towards -x, Howard Street towards +z.

use std::f64::consts::{PI, TAU};

use crate::building_model::{BuildingModel, Stuff};
use crate::skyline_chrysler::SkylineError;
use crate::skyline_kit::*;
use bevy_math::{DVec2, DVec3};

#[derive(Clone, Debug, PartialEq)]
pub struct SfmomaSpec {
    /// The 1995 building: front on Third Street, depth, the height of its central block.
    pub front: f64,
    pub depth: f64,
    pub centre_height: f64,
    /// Width of the central block and how many steps fall away on each side of it.
    pub centre_width: f64,
    pub steps: usize,
    /// The striped cylinder: radius, and the low and high points of its cut (130 ft at the top).
    pub drum: f64,
    pub cut_low: f64,
    pub cut_high: f64,
    /// Height of one stripe; black and white take turns.
    pub stripe: f64,
    /// The 2016 addition: height (200 ft), storeys (10), length along the block, depth, bow.
    pub addition: f64,
    pub addition_floors: usize,
    pub addition_length: f64,
    pub addition_depth: f64,
    pub bow: f64,
    /// Width of one rippled panel.
    pub panel: f64,
}

impl Default for SfmomaSpec {
    fn default() -> Self {
        Self {
            front: 260.0 * FT,
            depth: 190.0 * FT,
            centre_height: 74.0 * FT,
            centre_width: 100.0 * FT,
            steps: 3,
            drum: 34.0 * FT,
            cut_low: 100.0 * FT,
            cut_high: 130.0 * FT,
            stripe: 4.0 * FT,
            addition: 200.0 * FT,
            addition_floors: 10,
            addition_length: 420.0 * FT,
            addition_depth: 105.0 * FT,
            bow: 22.0 * FT,
            panel: 3.4,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SfmomaFacts {
    /// Top of the skylight.
    pub skylight: f64,
    /// Top of the addition.
    pub addition: f64,
    pub panels: usize,
    pub stripes: usize,
}

fn positive(what: &'static str, v: f64) -> Result<(), SkylineError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(SkylineError::BadSize(what))
    }
}

pub fn sfmoma(s: &SfmomaSpec) -> Result<(BuildingModel, SfmomaFacts), SkylineError> {
    for (w, v) in [
        ("front", s.front),
        ("depth", s.depth),
        ("centre_height", s.centre_height),
        ("centre_width", s.centre_width),
        ("drum", s.drum),
        ("cut_low", s.cut_low),
        ("cut_high", s.cut_high),
        ("stripe", s.stripe),
        ("addition", s.addition),
        ("addition_length", s.addition_length),
        ("addition_depth", s.addition_depth),
        ("panel", s.panel),
    ] {
        positive(w, v)?;
    }
    if s.steps == 0
        || s.addition_floors < 3
        || s.centre_width >= s.front
        || s.drum * 2.0 >= s.centre_width
        || s.cut_low <= s.centre_height
        || s.cut_high <= s.cut_low
    {
        return Err(SkylineError::TooSmall("sfmoma"));
    }
    // the frames bear; brick, stone, glass and the rippled screen hang on them
    let mut m = BuildingModel::default();
    let mut kit = Kit::default();
    // steel frames with concrete floors behind the brick (estimated bays of 30 ft), a concrete
    // core in the larger blocks
    let frame = Frame {
        column: Stuff::Steel,
        beam: Stuff::Steel,
        slab: Stuff::Concrete,
        core: Stuff::Concrete,
        core_bears: true,
        grid: DVec2::splat(30.0 * FT),
        origin: DVec2::ZERO,
        core_share: DVec2::new(0.25, 0.25),
        column_min: 0.35,
        column_max: 0.6,
        slab_thick: 0.3,
    };
    let (hw, d) = (s.front * 0.5, s.depth);
    let cw = s.centre_width * 0.5;

    // ---- the stepped brick blocks: the central block on the street line, steps falling away to
    // both sides, each a little further back from the street
    let step_w = (hw - cw) / s.steps as f64;
    let step_h = s.centre_height * 0.78 / s.steps as f64;
    // the central block: its body sits back 3.5 m so the entrance can open into it; a frame of
    // brick on the street line round the opening
    let ow = s.centre_width * 0.24;
    let oy1 = s.centre_height * 0.62;
    let mut blocks: Vec<([f64; 4], f64)> = vec![
        ([3.5, d, -cw, cw], s.centre_height),
        ([0.0, 3.5, -cw, -ow - 1.2], s.centre_height),
        ([0.0, 3.5, ow + 1.2, cw], s.centre_height),
    ];
    for k in 0..s.steps {
        let top = s.centre_height * 0.80 - step_h * k as f64;
        let back = 1.8 * (k + 1) as f64;
        for side in [-1.0, 1.0] {
            let (a, b) = (
                side * (cw + step_w * k as f64),
                side * (cw + step_w * (k + 1) as f64),
            );
            blocks.push(([back, d, a.min(b), a.max(b)], top));
        }
    }
    for &([x0, x1, z0, z1], top) in &blocks {
        brick_block(&mut m, &mut kit, &frame, [x0, x1, z0, z1], top);
    }
    // the lintel over the opening
    m.tint = 3.0;
    // a brick frame round a panel sunk 0.8 m, both banded like the walls
    let (ly0, ly1) = (oy1 + 1.0, s.centre_height - 0.6);
    let (lz0, lz1) = (-ow - 1.2, ow + 1.2);
    m.block(
        DVec3::new(0.8, ly0, lz0),
        DVec3::new(3.6, ly1, lz1),
        0.0,
        Stuff::Brick,
    );
    for (z0, z1) in [(lz0, lz0 + 1.6), (lz1 - 1.6, lz1)] {
        m.block(
            DVec3::new(0.0, ly0, z0),
            DVec3::new(0.8, ly1, z1),
            0.0,
            Stuff::Brick,
        );
    }
    m.block(
        DVec3::new(0.0, ly1 - 1.4, lz0),
        DVec3::new(0.8, ly1, lz1),
        0.0,
        Stuff::Brick,
    );
    m.block(
        DVec3::new(0.0, ly0, lz0),
        DVec3::new(0.8, ly0 + 0.9, lz1),
        0.0,
        Stuff::Brick,
    );
    let mut y = ly0 + 1.4;
    while y < ly1 - 1.6 {
        // bands in the sunk panel, and short ones on the frame
        m.block(
            DVec3::new(0.62, y, lz0 + 1.6),
            DVec3::new(0.8, y + 0.3, lz1 - 1.6),
            0.0,
            Stuff::Brick,
        );
        for (z0, z1) in [(lz0, lz0 + 1.6), (lz1 - 1.6, lz1)] {
            m.block(
                DVec3::new(-0.06, y, z0),
                DVec3::new(0.0, y + 0.3, z1),
                0.0,
                Stuff::Brick,
            );
        }
        y += 1.5;
    }
    // a stone string course under the frame
    m.tint = 4.0;
    m.block(
        DVec3::new(-0.25, ly0 - 0.2, lz0),
        DVec3::new(0.8, ly0, lz1),
        0.02,
        Stuff::Granite,
    );
    m.tint = 3.0;

    // ---- the entrance: a deep square opening in the central block, framed in black and white
    // stone, the glass doors under it
    let fr = EdgeFrame::new(DVec2::new(0.0, cw), DVec2::new(0.0, -cw));
    let (op0, op1) = (cw - ow, cw + ow);
    let oy0 = 0.0;
    let mut y = oy0;
    let mut stripes = 0;
    let mut k = 0;
    while y < oy1 {
        let y1 = (y + s.stripe).min(oy1);
        m.tint = if k % 2 == 0 { 4.0 } else { 3.0 };
        for (u0, u1) in [(op0 - 1.2, op0), (op1, op1 + 1.2)] {
            kit.slab_in(&mut m, &fr, [u0, u1], [y, y1], [-3.0, 0.25], Stuff::Granite);
        }
        stripes += 1;
        k += 1;
        y = y1;
    }
    m.tint = 1.0;
    kit.slab_in(
        &mut m,
        &fr,
        [op0 - 1.2, op1 + 1.2],
        [oy1, oy1 + 1.0],
        [-3.0, 0.3],
        Stuff::Granite,
    );
    m.tint = 5.0;
    kit.slab_in(
        &mut m,
        &fr,
        [op0, op1],
        [0.0, 6.2],
        [-3.2, -3.1],
        Stuff::Glass,
    );
    m.tint = 3.0;
    kit.slab_in(
        &mut m,
        &fr,
        [op0, op1],
        [6.2, oy1],
        [-3.4, -3.0],
        Stuff::Granite,
    );
    // granite steps and plinth along the whole front
    m.tint = 1.0;
    m.block(
        DVec3::new(-2.5, -0.3, -hw),
        DVec3::new(0.3, 0.15, hw),
        0.02,
        Stuff::Granite,
    );

    // ---- the drum: black and white stripes cut by a sloping plane, the elliptical skylight
    let c = DVec3::new(s.drum + 6.0, 0.0, 0.0);
    let (xf, xb) = (c.x - s.drum, c.x + s.drum);
    let cut =
        |x: f64| s.cut_low + (s.cut_high - s.cut_low) * ((x - xf) / (xb - xf)).clamp(0.0, 1.0);
    let sides = 64;
    let wall = 0.6;
    let mut y = s.centre_height - 1.0;
    let mut k = 0;
    while y < s.cut_high {
        let y1 = y + s.stripe;
        let mut mm = Mesher::default();
        for i in 0..sides {
            let (a0, a1) = (
                TAU * i as f64 / sides as f64,
                TAU * (i + 1) as f64 / sides as f64,
            );
            let p = |a: f64, r: f64| c + DVec3::new(r * a.cos(), 0.0, r * a.sin());
            let (o0, o1) = (p(a0, s.drum), p(a1, s.drum));
            let (t0, t1) = (y1.min(cut(o0.x)), y1.min(cut(o1.x)));
            if t0 <= y + 0.01 && t1 <= y + 0.01 {
                continue;
            }
            let (t0, t1) = (t0.max(y), t1.max(y));
            let (i0, i1) = (p(a0, s.drum - wall), p(a1, s.drum - wall));
            let q = |p: DVec3, h: f64| DVec3::new(p.x, h, p.z);
            // outside, inside, top, bottom
            mm.face(&[q(o0, y), q(o1, y), q(o1, t1), q(o0, t0)], 0.0);
            mm.face(&[q(i1, y), q(i0, y), q(i0, t0), q(i1, t1)], 0.0);
            mm.face(&[q(o0, t0), q(o1, t1), q(i1, t1), q(i0, t0)], 0.0);
            mm.face(&[q(i0, y), q(i1, y), q(o1, y), q(o0, y)], 0.0);
            // closing ends between neighbouring segments are hidden by the neighbours
        }
        if !mm.m.indices.is_empty() {
            m.tint = if k % 2 == 0 { 4.0 } else { 3.0 };
            m.once(mm.done(), Stuff::Granite);
            stripes += 1;
        }
        k += 1;
        y = y1;
    }
    // the skylight: glass on the cut, steel ribs across it front to back
    let slope = (s.cut_high - s.cut_low) / (xb - xf);
    let on = |x: f64, z: f64, lift: f64| DVec3::new(x, cut(x) + lift, z);
    let rim: Vec<DVec3> = (0..sides)
        .map(|i| {
            let a = TAU * i as f64 / sides as f64;
            on(
                c.x + (s.drum - wall) * a.cos(),
                c.z + (s.drum - wall) * a.sin(),
                -0.3,
            )
        })
        .collect();
    let up = DVec3::new(-slope, 1.0, 0.0).normalize() * 0.08;
    let mut mm = Mesher::default();
    let mut ring = rim.clone();
    if (ring[1] - ring[0]).cross(ring[2] - ring[1]).dot(up) < 0.0 {
        ring.reverse();
    }
    mm.prism(&ring, up);
    m.tint = 6.0;
    m.once(mm.done(), Stuff::Glass);
    m.tint = 0.0;
    let ribs = 13;
    for j in 1..ribs {
        let z = -s.drum + 2.0 * s.drum * j as f64 / ribs as f64;
        let half = ((s.drum - wall).powi(2) - z * z).max(0.0).sqrt();
        if half < 0.5 {
            continue;
        }
        let path = [on(c.x - half, z, -0.1), on(c.x + half, z, -0.1)];
        m.once(crate::building_trim::tube(&path, 0.12, 6), Stuff::Steel);
    }
    for x in [c.x - s.drum * 0.5, c.x, c.x + s.drum * 0.5] {
        let half = ((s.drum - wall).powi(2) - (x - c.x).powi(2))
            .max(0.0)
            .sqrt();
        let path = [on(x, -half, -0.05), on(x, half, -0.05)];
        m.once(crate::building_trim::tube(&path, 0.16, 6), Stuff::Steel);
    }

    // ---- the addition: a ten-storey screen of rippled white panels, bowed toward the east
    let gap = 6.0;
    let ax0 = d + gap;
    let ax1 = ax0 + s.addition_depth;
    let (az0, az1) = (-hw - 8.0, -hw - 8.0 + s.addition_length);
    let storey = s.addition / s.addition_floors as f64;
    let n_east = ((az1 - az0) / s.panel).round().max(4.0) as usize;
    let bow_x = |z: f64| ax1 + s.bow * (PI * (z - az0) / (az1 - az0)).sin();
    let mut panels = 0;
    // body: floors and a dark core so the screen never shows through
    let east: Vec<DVec2> = (0..=n_east)
        .map(|i| {
            let z = az0 + (az1 - az0) * i as f64 / n_east as f64;
            DVec2::new(bow_x(z) - 0.6, z)
        })
        .collect();
    let mut plan = vec![DVec2::new(ax0 + 0.6, az1), DVec2::new(ax0 + 0.6, az0)];
    plan.extend(east.iter().copied());
    // its frame: steel on 30 ft bays round a concrete core, floors one a bay
    let alv: Vec<f64> = (0..=s.addition_floors)
        .map(|f| {
            if f == s.addition_floors {
                s.addition - 0.5
            } else {
                storey * f as f64
            }
        })
        .collect();
    for f in 0..s.addition_floors {
        note_storey(&mut m, f, &plan, alv[f], alv[f + 1] - alv[f]);
    }
    let tower = [Tier {
        outline: plan.clone(),
        floors: [0, s.addition_floors],
    }];
    lay_frame(
        &mut m,
        &mut kit,
        &Frame {
            core_share: DVec2::new(0.3, 0.2),
            column_max: 0.7,
            ..frame
        },
        &tower,
        0,
        &alv,
    );
    // the east screen: panels two to a storey, each rippled; a few long window slots
    let east_face = |z: f64| {
        let slope = s.bow * PI / (az1 - az0) * (PI * (z - az0) / (az1 - az0)).cos();
        (DVec2::new(bow_x(z), z), DVec2::new(1.0, -slope).normalize())
    };
    m.tint = 3.0;
    let rows = s.addition_floors * 2;
    let ph = s.addition / rows as f64;
    for r in 1..rows {
        for i in 0..n_east {
            let (za, zb) = (
                az0 + (az1 - az0) * i as f64 / n_east as f64,
                az0 + (az1 - az0) * (i + 1) as f64 / n_east as f64,
            );
            // window slots run in bands across part of the screen
            let slot = r % 4 == 1 && ((i * 7 + r * 3) % 23) < 9;
            let (y0, y1) = (ph * r as f64, ph * (r + 1) as f64);
            if slot {
                let mut mm = Mesher::default();
                let (pa, pb) = (
                    DVec3::new(bow_x(za) - 1.3, y0 + 0.4, za),
                    DVec3::new(bow_x(zb) - 1.3, y0 + 0.4, zb),
                );
                let h = DVec3::Y * (ph - 0.8);
                // a pane 20 mm thick
                let mut bottom = vec![pa, pb, pb + DVec3::X * 0.02, pa + DVec3::X * 0.02];
                if (bottom[1] - bottom[0]).cross(bottom[2] - bottom[1]).dot(h) < 0.0 {
                    bottom.reverse();
                }
                mm.prism(&bottom, h);
                m.tint = 0.0;
                m.once(mm.done(), Stuff::Glass);
                m.tint = 3.0;
                // thin sill and head so the slot reads as cut into the screen
                m.once(
                    ripple_panel(&east_face, za, zb, y0, y0 + 0.4, r, i),
                    Stuff::Concrete,
                );
                m.once(
                    ripple_panel(&east_face, za, zb, y1 - 0.4, y1, r, i),
                    Stuff::Concrete,
                );
            } else {
                m.once(
                    ripple_panel(&east_face, za, zb, y0, y1, r, i),
                    Stuff::Concrete,
                );
            }
            panels += 1;
        }
    }
    // the Howard Street front: 25 ft of glass under the screen
    m.tint = 5.0;
    let hz = az1;
    let fr = EdgeFrame::new(DVec2::new(ax0, hz), DVec2::new(bow_x(hz), hz));
    kit.slab_in(
        &mut m,
        &fr,
        [0.0, fr.len],
        [0.0, 25.0 * FT],
        // this frame's outside is -z: the glass stands just inside the face, on the floor edge
        [0.3, 0.4],
        Stuff::Glass,
    );
    m.tint = 3.0;
    let mid = DVec2::new((ax0 + ax1) * 0.5, (az0 + az1) * 0.5);
    let howard = |t: f64| {
        let p = fr.at(t, 0.0, 0.0);
        let o = fr.at(t, 0.0, 1.0) - p;
        let (p, mut o) = (DVec2::new(p.x, p.z), DVec2::new(o.x, o.z));
        if o.dot(p - mid) < 0.0 {
            o = -o;
        }
        (p, o)
    };
    let nh = (fr.len / s.panel).round().max(1.0) as usize;
    for r in 1..rows {
        for i in 0..nh {
            let pw = fr.len / nh as f64;
            m.once(
                ripple_panel(
                    &howard,
                    pw * i as f64,
                    pw * (i + 1) as f64,
                    ph * r as f64,
                    ph * (r + 1) as f64,
                    r + 9,
                    i,
                ),
                Stuff::Concrete,
            );
            panels += 1;
        }
    }
    // the other faces: smooth white panels in the same courses, with joints
    for (a, b) in [
        (DVec2::new(ax0, az0), DVec2::new(ax0, az1)),
        (DVec2::new(bow_x(az0), az0), DVec2::new(ax0, az0)),
    ] {
        let fr = EdgeFrame::new(a, b);
        let n = (fr.len / s.panel).round().max(1.0) as usize;
        let pw = fr.len / n as f64;
        let line = |t: f64| {
            let p = fr.at(t, 0.0, 0.0);
            let o = fr.at(t, 0.0, 1.0) - p;
            let (p, mut o) = (DVec2::new(p.x, p.z), DVec2::new(o.x, o.z));
            // the panels face away from the middle of the building
            if o.dot(p - mid) < 0.0 {
                o = -o;
            }
            (p, o)
        };
        for r in 0..rows {
            for i in 0..n {
                m.once(
                    ripple_panel(
                        &line,
                        pw * i as f64,
                        pw * (i + 1) as f64,
                        ph * r as f64,
                        ph * (r + 1) as f64,
                        r + 5,
                        i,
                    ),
                    Stuff::Concrete,
                );
                panels += 1;
            }
        }
    }
    m.tint = 0.0;
    // the skin and ornament on the storey they are fixed at
    storeys_by_height(&mut m);

    let (_, hi) = m.bounds().unwrap_or_default();
    Ok((
        m,
        SfmomaFacts {
            skylight: s.cut_high,
            addition: hi.y,
            panels,
            stripes,
        },
    ))
}

/// One brick block of the 1995 building: a steel frame with gallery storeys of about 5.5 m,
/// faced in brick panels a storey high and at most 9 m long, with proud bands every 1.5 m, and a
/// dark stone coping.
fn brick_block(
    m: &mut BuildingModel,
    kit: &mut Kit,
    frame: &Frame,
    [x0, x1, z0, z1]: [f64; 4],
    top: f64,
) {
    let outline = rect(
        DVec2::new((x0 + x1) * 0.5, (z0 + z1) * 0.5),
        DVec2::new((x1 - x0) * 0.5, (z1 - z0) * 0.5),
    );
    let body = top - 0.6;
    let n = ((body / 5.5).round() as usize).max(1);
    let lv: Vec<f64> = (0..=n).map(|i| body * i as f64 / n as f64).collect();
    for f in 0..n {
        note_storey(m, f, &outline, lv[f], lv[f + 1] - lv[f]);
    }
    let tier = [Tier {
        outline: outline.clone(),
        floors: [0, n],
    }];
    m.tint = 0.0;
    lay_frame(m, kit, frame, &tier, 0, &lv);
    m.tint = 3.0;
    for e in 0..4 {
        let fr = EdgeFrame::new(outline[e], outline[(e + 1) % 4]);
        let k = (fr.len / 9.0).ceil().max(1.0) as usize;
        for f in 0..n {
            m.storey = f as u16;
            for i in 0..k {
                let (u0, u1) = (
                    fr.len * i as f64 / k as f64,
                    fr.len * (i + 1) as f64 / k as f64,
                );
                kit.slab_in(
                    m,
                    &fr,
                    [u0, u1],
                    [lv[f], lv[f + 1]],
                    [-0.4, 0.0],
                    Stuff::Brick,
                );
            }
        }
        // the striations: a proud band of brick on edge every 1.5 m
        let mut y = 1.2;
        while y < top - 1.4 {
            m.storey = lv.iter().rposition(|&l| l <= y).unwrap_or(0).min(n - 1) as u16;
            kit.slab_in(
                m,
                &fr,
                [0.0, fr.len],
                [y, y + 0.3],
                [-0.1, 0.035],
                Stuff::Brick,
            );
            y += 1.5;
        }
        // coping: black stone along the top of each wall
        m.tint = 1.0;
        m.storey = (n - 1) as u16;
        kit.slab_in(
            m,
            &fr,
            [-0.15, fr.len + 0.15],
            [body, top],
            [-0.55, 0.15],
            Stuff::Granite,
        );
        m.tint = 3.0;
    }
    m.storey = 0;
}

/// A white panel rippled in flowing horizontal waves, closed behind. `face(t)` gives the face
/// line in plan at `t` along it and the outward direction there; the panel spans `ta..tb`.
#[allow(clippy::too_many_arguments)]
fn ripple_panel(
    face: &dyn Fn(f64) -> (DVec2, DVec2),
    ta: f64,
    tb: f64,
    y0: f64,
    y1: f64,
    row: usize,
    col: usize,
) -> crate::building_pieces::PieceMesh {
    let (nu, nv) = (5, 12);
    let mut mm = Mesher::default();
    let pt = |u: f64, v: f64, depth: f64| {
        let t = ta + (tb - ta) * u;
        let y = y0 + (y1 - y0) * v;
        let (p, out) = face(t);
        // waves run along the screen and drift up and down, so neighbouring panels line up
        let wave = (TAU * (y / 2.3 + 0.55 * (t / 19.0 + row as f64 * 0.37).sin())).sin();
        // the swell: ripples grow and fade across the screen
        let swell =
            0.25 + 0.5 * (0.5 + 0.5 * (t / 23.0 + y / 31.0).sin() * (t / 57.0 - y / 19.0).cos());
        let edge = 1.0;
        let d = if depth > 0.0 {
            -depth
        } else {
            swell * wave * edge + 0.0 * col as f64
        };
        DVec3::new(p.x + out.x * d, y, p.y + out.y * d)
    };
    let mut ids = Vec::new();
    for j in 0..=nv {
        for i in 0..=nu {
            let (u, v) = (i as f64 / nu as f64, j as f64 / nv as f64);
            let p = pt(u, v, 0.0);
            let du = pt((u + 0.01).min(1.0), v, 0.0) - pt((u - 0.01).max(0.0), v, 0.0);
            let dv = pt(u, (v + 0.01).min(1.0), 0.0) - pt(u, (v - 0.01).max(0.0), 0.0);
            let mut n = du.cross(dv);
            let (_, out) = face(ta + (tb - ta) * u);
            if n.dot(DVec3::new(out.x, 0.0, out.y)) < 0.0 {
                n = -n;
            }
            ids.push(mm.v(p, n, DVec2::new(p.x + p.z, p.y), 0.0));
        }
    }
    for j in 0..nv {
        for i in 0..nu {
            let a = (j * (nu + 1) + i) as u32;
            mm.quad([a, a + 1, a + (nu + 1) as u32 + 1, a + (nu + 1) as u32]);
        }
    }
    // back 0.8 m deep (deeper than the deepest ripple), as a grid like the front, and the four edges stitched point by point so
    // the panel is a closed solid
    let mut back = Vec::new();
    for j in 0..=nv {
        for i in 0..=nu {
            let (u, v) = (i as f64 / nu as f64, j as f64 / nv as f64);
            back.push(pt(u, v, 0.8));
        }
    }
    let at = |i: usize, j: usize| j * (nu + 1) + i;
    let front_p = |i: usize, j: usize| pt(i as f64 / nu as f64, j as f64 / nv as f64, 0.0);
    for j in 0..nv {
        for i in 0..nu {
            let (_, out) = face(ta + (tb - ta) * (i as f64 + 0.5) / nu as f64);
            let n = -DVec3::new(out.x, 0.0, out.y);
            let q = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]
                .map(|k| mm.v(back[k], n, DVec2::ZERO, 0.0));
            mm.quad(q);
        }
    }
    let along = {
        let (p0, _) = face(ta);
        let (p1, _) = face(tb);
        let d = (p1 - p0).normalize_or(DVec2::X);
        DVec3::new(d.x, 0.0, d.y)
    };
    let side = |mm: &mut Mesher, f0: DVec3, f1: DVec3, b0: DVec3, b1: DVec3, n: DVec3| {
        let q = [f0, f1, b1, b0].map(|p| mm.v(p, n, DVec2::new(p.x + p.z, p.y), 0.0));
        mm.quad(q);
    };
    for i in 0..nu {
        side(
            &mut mm,
            front_p(i, 0),
            front_p(i + 1, 0),
            back[at(i, 0)],
            back[at(i + 1, 0)],
            -DVec3::Y,
        );
        side(
            &mut mm,
            front_p(i, nv),
            front_p(i + 1, nv),
            back[at(i, nv)],
            back[at(i + 1, nv)],
            DVec3::Y,
        );
    }
    for j in 0..nv {
        side(
            &mut mm,
            front_p(0, j),
            front_p(0, j + 1),
            back[at(0, j)],
            back[at(0, j + 1)],
            -along,
        );
        side(
            &mut mm,
            front_p(nu, j),
            front_p(nu, j + 1),
            back[at(nu, j)],
            back[at(nu, j + 1)],
            along,
        );
    }
    mm.done()
}

/// SFMOMA as it stands since 2016.
pub fn sfmoma_museum() -> Result<BuildingModel, SkylineError> {
    Ok(sfmoma(&SfmomaSpec::default())?.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sfmoma_meets_published_measures() {
        let (m, f) = sfmoma(&SfmomaSpec::default()).unwrap();
        // Wikipedia: skylight 130 ft high; Architectural Record: addition 200 ft, over 700 panels
        assert!((f.skylight / (130.0 * FT) - 1.0).abs() < 0.02);
        assert!(
            (f.addition / (200.0 * FT) - 1.0).abs() < 0.02,
            "{}",
            f.addition
        );
        assert!(f.panels > 700, "{} panels", f.panels);
        // the drum really is striped and really reaches the top of its cut
        let (_, hi) = m.bounds().unwrap();
        assert!(hi.y >= f.skylight - 0.5);
        assert!(f.stripes > 20);
        // demolish-anything: the frames bear, brick, stone, glass and screen hang; a storey on
        // every piece
        let bearing = m.pieces.iter().filter(|p| p.bears).count();
        assert!(m.pieces.len() <= 60_000, "{} pieces", m.pieces.len());
        assert!(bearing <= 20_000 && bearing > 1_000, "{bearing} bearing");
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
    fn sfmoma_builds_at_other_sizes_and_repeats() {
        for k in [0.6, 1.4] {
            let base = SfmomaSpec::default();
            let s = SfmomaSpec {
                front: base.front * k,
                depth: base.depth * k,
                centre_width: base.centre_width * k,
                drum: base.drum * k,
                addition_length: base.addition_length * k,
                addition_depth: base.addition_depth * k,
                ..base
            };
            let (m, _) = sfmoma(&s).unwrap();
            assert!(m.pieces.len() > 500);
        }
        let a = sfmoma(&SfmomaSpec::default()).unwrap().0;
        let b = sfmoma(&SfmomaSpec::default()).unwrap().0;
        assert_eq!(a.pieces, b.pieces);
        assert!(
            sfmoma(&SfmomaSpec {
                cut_high: 10.0,
                ..Default::default()
            })
            .is_err()
        );
    }
}
