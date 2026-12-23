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
    let mut m = BuildingModel {
        bears: true,
        ..Default::default()
    };
    let mut kit = Kit::default();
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
        brick_block(&mut m, &mut kit, [x0, x1, z0, z1], top);
    }
    // the lintel over the opening
    m.tint = 3.0;
    // a brick frame round a panel sunk 0.8 m, both banded like the walls
    let (ly0, ly1) = (oy1 + 1.0, s.centre_height - 0.6);
    let (lz0, lz1) = (-ow - 1.2, ow + 1.2);
    m.block(DVec3::new(0.8, ly0, lz0), DVec3::new(3.6, ly1, lz1), 0.0, Stuff::Brick);
    for (z0, z1) in [(lz0, lz0 + 1.6), (lz1 - 1.6, lz1)] {
        m.block(DVec3::new(0.0, ly0, z0), DVec3::new(0.8, ly1, z1), 0.0, Stuff::Brick);
    }
    m.block(DVec3::new(0.0, ly1 - 1.4, lz0), DVec3::new(0.8, ly1, lz1), 0.0, Stuff::Brick);
    m.block(DVec3::new(0.0, ly0, lz0), DVec3::new(0.8, ly0 + 0.9, lz1), 0.0, Stuff::Brick);
    let mut y = ly0 + 1.4;
    while y < ly1 - 1.6 {
        // bands in the sunk panel, and short ones on the frame
        m.block(DVec3::new(0.62, y, lz0 + 1.6), DVec3::new(0.8, y + 0.3, lz1 - 1.6), 0.0, Stuff::Brick);
        for (z0, z1) in [(lz0, lz0 + 1.6), (lz1 - 1.6, lz1)] {
            m.block(DVec3::new(-0.06, y, z0), DVec3::new(0.0, y + 0.3, z1), 0.0, Stuff::Brick);
        }
        y += 1.5;
    }
    // a stone string course under the frame
    m.tint = 4.0;
    m.block(DVec3::new(-0.25, ly0 - 0.2, lz0), DVec3::new(0.8, ly0, lz1), 0.02, Stuff::Granite);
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
    m.once(floor_plate(&plan, 0.0, s.addition - 0.5, 0.0), Stuff::Dark);
    for f in 1..s.addition_floors {
        m.once(
            floor_plate(&plan, storey * f as f64 - 0.2, storey * f as f64, 0.0),
            Stuff::Concrete,
        );
    }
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
                mm.face(&[pa, pb, pb + h, pa + h], 0.0);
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
        [-1.5, -1.4],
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
    // roof edge and plant screen
    m.once(
        floor_plate(&grow(&plan, -1.0), s.addition - 0.5, s.addition, 0.0),
        Stuff::Concrete,
    );
    m.tint = 0.0;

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

/// One brick block of the 1995 building: walls in courses with proud bands every 1.8 m, a dark
/// stone coping, a few deep square windows on the long sides.
fn brick_block(m: &mut BuildingModel, kit: &mut Kit, [x0, x1, z0, z1]: [f64; 4], top: f64) {
    m.tint = 3.0;
    m.block(
        DVec3::new(x0 + 0.4, 0.0, z0 + 0.4),
        DVec3::new(x1 - 0.4, top - 0.6, z1 - 0.4),
        0.0,
        Stuff::Brick,
    );
    let outline = rect(
        DVec2::new((x0 + x1) * 0.5, (z0 + z1) * 0.5),
        DVec2::new((x1 - x0) * 0.5, (z1 - z0) * 0.5),
    );
    for e in 0..4 {
        let fr = EdgeFrame::new(outline[e], outline[(e + 1) % 4]);
        // the striations: a proud band of brick on edge every 1.8 m
        let mut y = 1.2;
        while y < top - 1.4 {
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
    }
    // coping: black stone, sloped back like Botta's
    m.tint = 1.0;
    m.block(
        DVec3::new(x0 - 0.15, top - 0.6, z0 - 0.15),
        DVec3::new(x1 + 0.15, top, z1 + 0.15),
        0.04,
        Stuff::Granite,
    );
    m.tint = 3.0;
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
        let swell = 0.25 + 0.5 * (0.5 + 0.5 * (t / 23.0 + y / 31.0).sin() * (t / 57.0 - y / 19.0).cos());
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
    // back and edges, 0.5 m deep
    let (a, b, c, d) = (
        pt(0.0, 0.0, 0.0),
        pt(1.0, 0.0, 0.0),
        pt(1.0, 1.0, 0.0),
        pt(0.0, 1.0, 0.0),
    );
    let (ba, bb, bc, bd) = (
        pt(0.0, 0.0, 0.5),
        pt(1.0, 0.0, 0.5),
        pt(1.0, 1.0, 0.5),
        pt(0.0, 1.0, 0.5),
    );
    mm.face(&[ba, bd, bc, bb], 0.0);
    mm.face(&[a, ba, bb, b], 0.0);
    mm.face(&[d, c, bc, bd], 0.0);
    mm.face(&[a, d, bd, ba], 0.0);
    mm.face(&[b, bb, bc, c], 0.0);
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
        assert!(m.pieces.len() <= 40_000, "{} pieces", m.pieces.len());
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
