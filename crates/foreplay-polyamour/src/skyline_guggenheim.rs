// SPDX-License-Identifier: MPL-2.0
//! The Solomon R. Guggenheim Museum, New York, 1959 (`foreplay-polyamour::skyline_guggenheim`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Published measures used (Wikipedia, "Solomon R. Guggenheim Museum"; New York City Landmarks
//! Preservation Commission designation report LP-1775): a ramp 1,416 ft long at a 5 % slope,
//! 25 ft wide at the bottom and 32 ft at the top, in 70 sections, rising to the sixth level;
//! a parapet 36 in high on the atrium side; walls leaning out at 97 degrees; twelve equally
//! spaced concrete ribs; a skylight dome about 95 ft above the floor in twelve parts; the
//! four-storey round "monitor" to the north; the ten-storey annex of 1992, 32 ft wide and
//! 135 ft tall with a limestone grid; sprayed concrete painted ivory.
//!
//! Commonly quoted but not in those sources: the rotunda is about 100 ft across at the bottom
//! and 128 ft at the top. Estimated from photographs: the band and slot heights, the size and
//! place of the monitor and the annex, the turning direction of the ramp.
//!
//! Fifth Avenue is towards -x, 88th Street towards +z, 89th Street towards -z.

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::PieceMesh;
use crate::skyline_chrysler::SkylineError;
use crate::skyline_kit::*;
use bevy_math::{DVec2, DVec3};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Debug, PartialEq)]
pub struct GuggenheimSpec {
    /// Ramp: 1,416 ft at 5 %.
    pub ramp_length: f64,
    pub slope: f64,
    /// Ramp width at the bottom and the top: 25 ft and 32 ft.
    pub width_bottom: f64,
    pub width_top: f64,
    /// Outer radius at the bottom and the top: 50 ft and 64 ft.
    pub radius_bottom: f64,
    pub radius_top: f64,
    /// Sections the ramp is poured in: 70.
    pub sections: usize,
    /// Radial ribs per turn: 12.
    pub ribs: usize,
    /// Parapet on the atrium side: 36 in.
    pub parapet: f64,
    /// Height of the outer band above each floor, the rest up to the next floor is the slot.
    pub band: f64,
    /// Top of the skylight above the floor: about 95 ft.
    pub dome_top: f64,
    pub monitor: bool,
    pub annex: bool,
}

impl Default for GuggenheimSpec {
    fn default() -> Self {
        Self {
            ramp_length: 1416.0 * FT,
            slope: 0.05,
            width_bottom: 25.0 * FT,
            width_top: 32.0 * FT,
            radius_bottom: 50.0 * FT,
            radius_top: 64.0 * FT,
            sections: 70,
            ribs: 12,
            parapet: 36.0 * 0.0254,
            band: 2.75,
            dome_top: 95.0 * FT,
            monitor: true,
            annex: true,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GuggenheimFacts {
    /// Length of the ramp's middle line, sloped.
    pub ramp_length: f64,
    pub turns: f64,
    pub rise: f64,
    pub sections: usize,
    pub ribs: usize,
    pub dome_top: f64,
    pub radius_bottom: f64,
    pub radius_top: f64,
}

/// The spiral: everything as a function of the angle turned from the start.
struct Spiral {
    turn: f64,
    rise: f64,
    r0: f64,
    r1: f64,
    w0: f64,
    w1: f64,
    floor0: f64,
}

impl Spiral {
    fn t(&self, a: f64) -> f64 {
        (a / self.turn).clamp(0.0, 1.0)
    }
    fn outer(&self, a: f64) -> f64 {
        self.r0 + (self.r1 - self.r0) * self.t(a)
    }
    fn width(&self, a: f64) -> f64 {
        self.w0 + (self.w1 - self.w0) * self.t(a)
    }
    fn inner(&self, a: f64) -> f64 {
        self.outer(a) - self.width(a)
    }
    fn floor(&self, a: f64) -> f64 {
        self.floor0 + self.rise * self.t(a)
    }
    /// Rise of one full turn.
    fn storey(&self) -> f64 {
        self.rise * TAU / self.turn
    }
}

/// Solves the total angle so that the sloped middle line is `length` long.
fn solve_turn(s: &GuggenheimSpec) -> f64 {
    let rise = s.ramp_length * s.slope / (1.0 + s.slope * s.slope).sqrt();
    let mid = |t: f64| {
        let r = s.radius_bottom + (s.radius_top - s.radius_bottom) * t;
        let w = s.width_bottom + (s.width_top - s.width_bottom) * t;
        r - w * 0.5
    };
    let length = |turn: f64| {
        let n = 400;
        (0..n)
            .map(|i| {
                let t = (i as f64 + 0.5) / n as f64;
                let da = turn / n as f64;
                (mid(t) * da).hypot(rise / n as f64)
            })
            .sum::<f64>()
    };
    let (mut lo, mut hi) = (1.0, 200.0);
    for _ in 0..60 {
        let m = 0.5 * (lo + hi);
        if length(m) < s.ramp_length {
            lo = m
        } else {
            hi = m
        }
    }
    0.5 * (lo + hi)
}

/// Sweeps a closed section, given in (radius, height) counter-clockwise for each angle, about
/// the vertical through `at` from `a0` to `a1`. Flat across the section's edges, smooth around.
fn loft(
    at: DVec3,
    a0: f64,
    a1: f64,
    steps: usize,
    section: &dyn Fn(f64) -> Vec<DVec2>,
) -> PieceMesh {
    let mut mm = Mesher::default();
    let rows: Vec<(f64, Vec<DVec2>)> = (0..=steps)
        .map(|i| {
            let a = a0 + (a1 - a0) * i as f64 / steps as f64;
            (a, section(a))
        })
        .collect();
    let n = rows[0].1.len();
    let pos = |a: f64, q: DVec2| at + DVec3::new(q.x * a.cos(), q.y, q.x * a.sin());
    for j in 0..n {
        let k = (j + 1) % n;
        let mut prev: Option<[u32; 2]> = None;
        for (a, sec) in &rows {
            let d = sec[k] - sec[j];
            let radial = DVec3::new(a.cos(), 0.0, a.sin());
            let nn = radial * d.y - DVec3::Y * d.x;
            let along = d.length() * 0.0;
            let ids = [
                mm.v(pos(*a, sec[j]), nn, DVec2::new(a * sec[j].x, along), 0.2),
                mm.v(
                    pos(*a, sec[k]),
                    nn,
                    DVec2::new(a * sec[k].x, d.length()),
                    0.2,
                ),
            ];
            if let Some(p) = prev {
                mm.quad([p[0], p[1], ids[1], ids[0]]);
            }
            prev = Some(ids);
        }
    }
    for (end, sign) in [(0usize, -1.0), (steps, 1.0)] {
        let (a, sec) = &rows[end];
        let t = DVec3::new(-a.sin(), 0.0, a.cos()) * sign;
        let tris = triangulate_region(std::slice::from_ref(sec));
        let ids: Vec<u32> = sec.iter().map(|&q| mm.v(pos(*a, q), t, q, 0.5)).collect();
        for tr in tris {
            mm.tri(tr.map(|i| ids[i as usize]));
        }
    }
    mm.done()
}

/// Lays a lofted section from `a0` to `a1` as separate pours, none longer than `most` metres
/// along the arc at radius `r`: the joints a poured ring really has.
#[allow(clippy::too_many_arguments)]
fn pours(
    m: &mut BuildingModel,
    at: DVec3,
    a0: f64,
    a1: f64,
    r: f64,
    most: f64,
    section: &dyn Fn(f64) -> Vec<DVec2>,
    stuff: Stuff,
) -> usize {
    let n = ((a1 - a0).abs() * r.max(0.5) / most).ceil().max(1.0) as usize;
    for k in 0..n {
        let (b0, b1) = (
            a0 + (a1 - a0) * k as f64 / n as f64,
            a0 + (a1 - a0) * (k + 1) as f64 / n as f64,
        );
        let steps = (((b1 - b0).abs() / 0.05).ceil() as usize).max(2);
        m.once(loft(at, b0, b1, steps, section), stuff);
    }
    n
}

/// A slice of a round slab from the middle out to `r`, between two heights, as a closed solid.
fn sector(c: DVec2, r: f64, a0: f64, a1: f64, y0: f64, y1: f64) -> PieceMesh {
    let n = (((a1 - a0) / 0.05).ceil() as usize).max(2);
    let mut p = vec![c];
    for i in 0..=n {
        let a = a0 + (a1 - a0) * i as f64 / n as f64;
        p.push(c + DVec2::new(r * a.cos(), r * a.sin()));
    }
    extrude(&p, y0, y1)
}

/// Round slab in sectors no wider than `most` at its rim.
fn round_slab(m: &mut BuildingModel, c: DVec2, r: f64, y0: f64, y1: f64, most: f64, stuff: Stuff) {
    let n = ((TAU * r / most).ceil() as usize).max(3);
    for k in 0..n {
        let (a0, a1) = (TAU * k as f64 / n as f64, TAU * (k + 1) as f64 / n as f64);
        m.once(sector(c, r, a0, a1, y0, y1), stuff);
    }
}

pub fn guggenheim(s: &GuggenheimSpec) -> Result<(BuildingModel, GuggenheimFacts), SkylineError> {
    for (w, v) in [
        ("ramp_length", s.ramp_length),
        ("slope", s.slope),
        ("width_bottom", s.width_bottom),
        ("width_top", s.width_top),
        ("radius_bottom", s.radius_bottom),
        ("radius_top", s.radius_top),
        ("parapet", s.parapet),
        ("band", s.band),
        ("dome_top", s.dome_top),
    ] {
        if !(v.is_finite() && v > 0.0) {
            return Err(SkylineError::BadSize(w));
        }
    }
    if s.width_bottom >= s.radius_bottom - 2.0 || s.width_top >= s.radius_top - 2.0 {
        return Err(SkylineError::TooSmall("radius_bottom"));
    }
    if s.sections < 4 {
        return Err(SkylineError::TooSmall("sections"));
    }
    let turn = solve_turn(s);
    let rise = s.ramp_length * s.slope / (1.0 + s.slope * s.slope).sqrt();
    let sp = Spiral {
        turn,
        rise,
        r0: s.radius_bottom,
        r1: s.radius_top,
        w0: s.width_bottom,
        w1: s.width_top,
        floor0: 0.15,
    };
    let storey = sp.storey();
    let band = s.band.min(storey - 1.2);
    let slab = 0.55;
    let lean = (7.0_f64).to_radians().tan();
    // one cast-in-place concrete structure: ramp slab, outer band, radial webs and roof ring
    // bear, laid in pours; glass, sills and parapets do not
    let mut m = BuildingModel {
        tint: 1.0,
        ..Default::default()
    };
    // a storey a turn
    let turns = (turn / TAU).ceil() as usize;
    for k in 0..=turns {
        let a = (TAU * k as f64).min(turn);
        let circle: Vec<DVec2> = (0..48)
            .map(|i| {
                let t = TAU * i as f64 / 48.0;
                DVec2::new(sp.outer(a) * t.cos(), sp.outer(a) * t.sin())
            })
            .collect();
        note_storey(
            &mut m,
            k,
            &circle,
            if k == 0 { 0.0 } else { sp.floor(a) },
            storey,
        );
    }
    let on_turn = |a: f64| ((a / TAU).floor() as usize).min(turns) as u16;
    let at = DVec3::ZERO;
    let roof = sp.floor(turn) + storey;
    let top_full = |a: f64| a > turn - TAU;
    // ---- the ramp in its sections: slab, outer band, slot glass, atrium parapet
    // pours of the ramp no longer than 8 m at the outer wall; the band and parapet in 3 m panels
    let n_pours = (turn * sp.outer(turn).max(sp.outer(0.0)) / 8.0)
        .ceil()
        .max(s.sections as f64) as usize;
    let per = turn / n_pours as f64;
    let steps = ((per / 0.05).ceil() as usize).max(4);
    for i in 0..n_pours {
        let (a0, a1) = (per * i as f64, per * (i + 1) as f64);
        m.storey = on_turn((a0 + a1) * 0.5);
        // floor slab, its underside is the ceiling of the turn below
        let slab_sec = |a: f64| {
            let (ri, ro, y) = (sp.inner(a), sp.outer(a), sp.floor(a));
            vec![
                DVec2::new(ri, y - slab),
                DVec2::new(ro - 0.3, y - slab),
                DVec2::new(ro - 0.3, y),
                DVec2::new(ri, y),
            ]
        };
        m.tint = 1.0;
        m.bears = true;
        m.once(loft(at, a0, a1, steps, &slab_sec), Stuff::Concrete);
        // the band: the outside wall of this turn, leaning out, rounded at its lip; on the first
        // turn it comes down to the ground, on the last it goes up to the flat roof line
        let band_sec = |a: f64| {
            let (ro, y) = (sp.outer(a), sp.floor(a));
            let bottom = if a < TAU { 0.0 } else { y - slab };
            let top = if top_full(a) { roof - 0.25 } else { y + band };
            let h = top - bottom;
            let out = |dy: f64| ro + (dy - (y - bottom)).max(-1.0) * lean;
            vec![
                DVec2::new(ro - 0.35, bottom),
                DVec2::new(out(0.0) - 0.04, bottom),
                DVec2::new(out(h - 0.25), top - 0.25),
                DVec2::new(out(h - 0.25) - 0.08, top),
                DVec2::new(ro - 0.35, top),
            ]
        };
        pours(
            &mut m,
            at,
            a0,
            a1,
            sp.outer(a1),
            3.0,
            &band_sec,
            Stuff::Concrete,
        );
        m.bears = false;
        // the slot of glass between this band and the slab of the turn above
        if !top_full(a0) {
            let slot_sec = |a: f64| {
                let (ro, y) = (sp.outer(a), sp.floor(a));
                let (y0, y1) = (y + band, y + storey - slab);
                vec![
                    DVec2::new(ro - 1.05, y0),
                    DVec2::new(ro - 1.0, y0),
                    DVec2::new(ro - 1.0, y1),
                    DVec2::new(ro - 1.05, y1),
                ]
            };
            m.tint = 5.0;
            m.once(loft(at, a0, a1, steps, &slot_sec), Stuff::Glass);
            // the sill of the slot
            let sill_sec = |a: f64| {
                let (ro, y) = (sp.outer(a), sp.floor(a));
                vec![
                    DVec2::new(ro - 1.1, y + band - 0.25),
                    DVec2::new(ro - 0.3, y + band - 0.25),
                    DVec2::new(ro - 0.3, y + band),
                    DVec2::new(ro - 1.1, y + band),
                ]
            };
            m.tint = 1.0;
            m.once(loft(at, a0, a1, steps, &sill_sec), Stuff::Concrete);
        }
        // the parapet on the atrium side, its face also leaning
        let par_sec = |a: f64| {
            let (ri, y) = (sp.inner(a), sp.floor(a));
            vec![
                DVec2::new(ri - 0.05, y - slab - 0.35),
                DVec2::new(ri + 0.28, y - slab - 0.35),
                DVec2::new(ri + 0.28, y + s.parapet),
                DVec2::new(ri + 0.12, y + s.parapet + 0.06),
                DVec2::new(ri - 0.05 - s.parapet * lean, y + s.parapet),
            ]
        };
        pours(
            &mut m,
            at,
            a0,
            a1,
            sp.inner(a1),
            3.0,
            &par_sec,
            Stuff::Concrete,
        );
    }
    // ---- the ribs: radial webs from the outer wall in, between each floor and the one above
    let mut ribs = 0;
    let rib_step = TAU / s.ribs as f64;
    let mut a = rib_step * 0.5;
    while a < turn - 0.2 {
        let (ro, y) = (sp.outer(a), sp.floor(a));
        let w = sp.width(a);
        let top = if top_full(a) {
            roof - 0.25
        } else {
            y + storey - slab
        };
        let rib_sec = |b: f64| {
            let _ = b;
            vec![
                DVec2::new(ro - w * 0.3, y),
                DVec2::new(ro - 0.3, y),
                DVec2::new(ro - 0.3, top),
                DVec2::new(ro - w * 0.3 - 0.4, top),
                DVec2::new(ro - w * 0.3, top - 0.8),
            ]
        };
        let half = 0.18 / ro;
        m.storey = on_turn(a);
        m.bears = true;
        m.once(loft(at, a - half, a + half, 1, &rib_sec), Stuff::Concrete);
        m.bears = false;
        ribs += 1;
        a += rib_step;
    }
    // ---- the roof ring and the skylight dome
    let ri_top = sp.inner(turn);
    let ro_top = sp.outer(turn);
    let roof_sec = |_: f64| {
        vec![
            DVec2::new(ri_top - 0.2, roof - 0.7),
            DVec2::new(ro_top + 0.1, roof - 0.7),
            DVec2::new(ro_top + 0.1, roof - 0.25),
            DVec2::new(ri_top - 0.2, roof - 0.25),
        ]
    };
    m.storey = turns as u16;
    m.bears = true;
    pours(
        &mut m,
        at,
        0.0,
        TAU,
        ro_top,
        8.0,
        &roof_sec,
        Stuff::Concrete,
    );
    // the last bit of floor that closes the top turn
    let (dome_r, dome_base) = (ri_top + 0.4, roof - 0.25);
    let curb = |_: f64| {
        vec![
            DVec2::new(dome_r - 0.1, dome_base),
            DVec2::new(dome_r + 0.6, dome_base),
            DVec2::new(dome_r + 0.6, dome_base + 0.9),
            DVec2::new(dome_r - 0.1, dome_base + 1.0),
        ]
    };
    pours(
        &mut m,
        at,
        0.0,
        TAU,
        dome_r + 0.6,
        3.0,
        &curb,
        Stuff::Concrete,
    );
    m.bears = false;
    let apex = s.dome_top.max(dome_base + 2.0);
    let cap = |r: f64| {
        // spherical cap through the rim and the apex
        let h = apex - (dome_base + 1.0);
        let rr = (dome_r * dome_r + h * h) / (2.0 * h);
        apex - rr + (rr * rr - r * r).max(0.0).sqrt()
    };
    let sectors = 12;
    for k in 0..sectors {
        let (b0, b1) = (
            TAU * k as f64 / sectors as f64,
            TAU * (k + 1) as f64 / sectors as f64,
        );
        // glass of one sector, as a thin shell
        let glass_sec = |_: f64| {
            let mut out = Vec::new();
            let n = 10;
            for i in 0..=n {
                let r = dome_r * (1.0 - i as f64 / n as f64) + 0.02;
                out.push(DVec2::new(r, cap(r)));
            }
            for i in (0..=n).rev() {
                let r = dome_r * (1.0 - i as f64 / n as f64) + 0.02;
                out.push(DVec2::new(r, cap(r) - 0.05));
            }
            out
        };
        // clear glass: the sky shows through (tint 6)
        m.tint = 6.0;
        m.once(
            loft(at, b0 + 0.004, b1 - 0.004, 12, &glass_sec),
            Stuff::Glass,
        );
        // the rib on its edge: six of them run on over the top as hairpins
        let rib_sec = |_: f64| {
            let n = 12;
            let mut out = Vec::new();
            for i in 0..=n {
                let r = (dome_r + 0.3) * (1.0 - i as f64 / n as f64) + 0.15;
                out.push(DVec2::new(r, cap(r.min(dome_r)) + 0.35));
            }
            for i in (0..=n).rev() {
                let r = (dome_r + 0.3) * (1.0 - i as f64 / n as f64) + 0.15;
                out.push(DVec2::new(r, cap(r.min(dome_r)) - 0.1));
            }
            out
        };
        m.tint = 1.0;
        let w = 0.22 / dome_r;
        m.bears = true;
        m.once(loft(at, b0 - w, b0 + w, 2, &rib_sec), Stuff::Concrete);
        m.bears = false;
    }
    // the atrium floor: terrazzo with a shallow round pool
    let r_floor = sp.inner(0.0) + 0.2;
    m.tint = 0.0;
    m.storey = 0;
    m.bears = true;
    round_slab(&mut m, DVec2::ZERO, r_floor, -0.4, 0.15, 8.0, Stuff::Paving);
    // ground floor wall closing the first turn on the inside, under the ramp
    let under = |a: f64| {
        let (ri, y) = (sp.inner(a), sp.floor(a));
        vec![
            DVec2::new(ri - 0.05, 0.0),
            DVec2::new(ri + 0.25, 0.0),
            DVec2::new(ri + 0.25, (y - slab - 0.35).max(0.05)),
            DVec2::new(ri - 0.05, (y - slab - 0.35).max(0.05)),
        ]
    };
    m.tint = 1.0;
    pours(
        &mut m,
        at,
        0.6,
        TAU,
        sp.inner(0.0),
        3.0,
        &under,
        Stuff::Concrete,
    );
    m.bears = false;

    if s.monitor {
        monitor(&mut m, s);
    }
    if s.annex {
        annex(&mut m, s);
    }
    m.tint = 0.0;

    let length = (0..2000)
        .map(|i| {
            let (a0, a1) = (turn * i as f64 / 2000.0, turn * (i + 1) as f64 / 2000.0);
            let mid = |a: f64| sp.outer(a) - sp.width(a) * 0.5;
            let p = |a: f64| DVec3::new(mid(a) * a.cos(), sp.floor(a), mid(a) * a.sin());
            p(a1).distance(p(a0))
        })
        .sum();
    Ok((
        m,
        GuggenheimFacts {
            ramp_length: length,
            turns: turn / TAU,
            rise,
            sections: s.sections,
            ribs,
            dome_top: apex,
            radius_bottom: sp.outer(0.0),
            radius_top: sp.outer(turn),
        },
    ))
}

/// Where the monitor stands: north of the rotunda, its front on the same line along Fifth Avenue.
pub fn monitor_centre(s: &GuggenheimSpec) -> DVec2 {
    let r = s.radius_bottom * 0.52;
    DVec2::new(-s.radius_bottom + r, -(s.radius_bottom + 7.0 + r))
}

/// The four-storey round office building: two round concrete storeys, two cantilevered above
/// with a ribbon of windows, a flat round roof; and the long band at the second floor that ties
/// it to the rotunda along Fifth Avenue.
fn monitor(m: &mut BuildingModel, s: &GuggenheimSpec) {
    let c = monitor_centre(s);
    let at = DVec3::new(c.x, 0.0, c.y);
    let r = s.radius_bottom * 0.52;
    let storey = 3.6;
    m.tint = 1.0;
    // ground and first floor: a drum with a deep ribbon window, held up by round columns
    // behind the glass (estimated: one every 3 m)
    let old = (m.bears, m.storey);
    m.storey = 0;
    m.bears = true;
    let sill = |_: f64| {
        vec![
            DVec2::new(r - 0.4, 0.0),
            DVec2::new(r, 0.0),
            DVec2::new(r, 0.9),
            DVec2::new(r - 0.4, 0.9),
        ]
    };
    pours(m, at, 0.0, TAU, r, 3.0, &sill, Stuff::Concrete);
    let posts = ((TAU * r) / 3.0).round() as usize;
    for i in 0..posts {
        let a = TAU * (i as f64 + 0.5) / posts as f64;
        let c = DVec2::new(c.x + (r - 1.0) * a.cos(), c.y + (r - 1.0) * a.sin());
        m.once(
            sector(c, 0.25, 0.0, TAU, 0.9, storey * 2.0 - 0.9),
            Stuff::Concrete,
        );
    }
    m.bears = false;
    m.tint = 5.0; // plain dark glass: curved panes alias with rooms drawn behind
    let pane = |_: f64| {
        vec![
            DVec2::new(r - 0.62, 0.9),
            DVec2::new(r - 0.6, 0.9),
            DVec2::new(r - 0.6, storey * 2.0 - 0.9),
            DVec2::new(r - 0.62, storey * 2.0 - 0.9),
        ]
    };
    pours(m, at, 0.0, TAU, r, 3.0, &pane, Stuff::Glass);
    m.tint = 1.0;
    m.bears = true;
    m.storey = 1;
    let ledge = |_: f64| {
        vec![
            DVec2::new(r - 0.4, storey * 2.0 - 0.9),
            DVec2::new(r + 0.2, storey * 2.0 - 0.9),
            DVec2::new(r + 1.6, storey * 2.0),
            DVec2::new(r + 1.6, storey * 2.0 + 0.9),
            DVec2::new(r - 0.4, storey * 2.0 + 0.9),
        ]
    };
    pours(m, at, 0.0, TAU, r + 1.6, 3.0, &ledge, Stuff::Concrete);
    // its floors, poured in sectors
    for k in 1..4 {
        m.storey = k as u16;
        round_slab(
            m,
            c,
            if k == 1 { r - 0.4 } else { r + 1.2 },
            storey * (1.0 + k as f64) + 0.6,
            storey * (1.0 + k as f64) + 0.9,
            8.0,
            Stuff::Concrete,
        );
    }
    m.bears = false;
    // the cantilevered storeys: aluminium windows with half-round heads, a band between
    let up = r + 1.6;
    let panes = ((TAU * up) / 2.2).round() as usize;
    let mut kit = Kit::default();
    for k in 0..2 {
        m.storey = 2 + k as u16;
        let y0 = storey * (2.0 + k as f64) + 0.9;
        let h = storey - 1.2;
        for i in 0..panes {
            let a = TAU * (i as f64 + 0.5) / panes as f64;
            let f = EdgeFrame::new(
                DVec2::new(c.x + up * (a - 0.02).cos(), c.y + up * (a - 0.02).sin()),
                DVec2::new(c.x + up * (a + 0.02).cos(), c.y + up * (a + 0.02).sin()),
            );
            let (wp, gp) = kit.window(m, 1.5, h, 1, 2, Stuff::Aluminium);
            let p = DVec3::new(c.x + (up - 0.35) * a.cos(), y0, c.y + (up - 0.35) * a.sin());
            let turn = bevy_math::DMat3::from_cols(
                DVec3::new(-a.sin(), 0.0, a.cos()),
                DVec3::Y,
                DVec3::new(a.cos(), 0.0, a.sin()),
            );
            let _ = f;
            crate::iron_glass::put(m, wp, p, turn);
            crate::iron_glass::put(m, gp, p, turn);
        }
        let pier_sec = |_: f64| {
            vec![
                DVec2::new(up - 0.6, y0),
                DVec2::new(up - 0.3, y0),
                DVec2::new(up - 0.3, y0 + h),
                DVec2::new(up - 0.6, y0 + h),
            ]
        };
        // the wall behind the windows
        m.bears = true;
        pours(m, at, 0.0, TAU, up, 3.0, &pier_sec, Stuff::Concrete);
        let band_sec = |_: f64| {
            vec![
                DVec2::new(up - 0.4, y0 + h),
                DVec2::new(up + 0.05, y0 + h),
                DVec2::new(up + 0.05, y0 + storey),
                DVec2::new(up - 0.4, y0 + storey),
            ]
        };
        pours(m, at, 0.0, TAU, up, 3.0, &band_sec, Stuff::Concrete);
        m.bears = false;
    }
    // the roof: a thin round slab with an overhang
    let top = storey * 4.0 + 0.9;
    m.storey = 3;
    m.bears = true;
    round_slab(m, c, up + 0.6, top, top + 0.45, 8.0, Stuff::Concrete);
    // the long band along Fifth Avenue, round at its north end
    let x0 = -s.radius_bottom - 0.6;
    let (z0, z1) = (c.y, -s.radius_bottom * 0.4);
    let y0 = storey - 0.4;
    let mut outline: Vec<DVec2> = Vec::new();
    outline.push(DVec2::new(x0, z1));
    for i in 0..=16 {
        let a = PI * f64::from(i) / 16.0;
        outline.push(DVec2::new(x0 + 7.0 - 7.0 * a.cos(), z0 - 7.0 * a.sin()));
    }
    outline.push(DVec2::new(x0 + 14.0, z1));
    // poured in lengths of at most 8 m, on posts behind the shop glass
    m.storey = 0;
    let (zl, zh) = (z0.min(z1) - 7.0, z0.max(z1));
    let k = ((zh - zl) / 8.0).ceil().max(1.0) as usize;
    for i in 0..k {
        let (za, zb) = (
            zl + (zh - zl) * i as f64 / k as f64,
            zl + (zh - zl) * (i + 1) as f64 / k as f64,
        );
        for (xa, xb) in [(x0 - 1.0, x0 + 7.0), (x0 + 7.0, x0 + 15.0)] {
            let piece = clip_box(&outline, DVec2::new(xa, za), DVec2::new(xb, zb));
            if piece.len() >= 3 {
                m.once(extrude(&piece, y0, y0 + 2.2), Stuff::Concrete);
            }
        }
        let zc = (za + zb) * 0.5;
        if zc < z1 && zc > z0 + 2.0 {
            m.block(
                DVec3::new(x0 + 2.4, 0.0, zc - 0.2),
                DVec3::new(x0 + 2.8, y0, zc + 0.2),
                0.0,
                Stuff::Concrete,
            );
        }
    }
    m.bears = false;
    // shop-front glass under the band
    m.tint = 5.0; // plain dark glass: curved panes alias with rooms drawn behind
    m.block(
        DVec3::new(x0 + 2.0, 0.05, z0 + 2.0),
        DVec3::new(x0 + 2.2, y0, z1),
        0.01,
        Stuff::Glass,
    );
    m.block(
        DVec3::new(x0 + 2.2, 0.0, z0 + 2.0),
        DVec3::new(x0 + 12.0, y0, z1),
        0.01,
        Stuff::Dark,
    );
    (m.bears, m.storey) = old;
}

/// The ten-storey annex behind, with its limestone grid.
fn annex(m: &mut BuildingModel, s: &GuggenheimSpec) {
    let c = monitor_centre(s);
    let mut kit = Kit::default();
    // steel frame, concrete floors and core (estimated)
    kit.frame = Some(Frame {
        grid: DVec2::splat(7.0),
        core_share: DVec2::new(0.3, 0.3),
        column_max: 0.55,
        ..Frame::default()
    });
    let half = DVec2::new(13.0, 32.0 * FT * 0.5);
    let centre = DVec2::new(c.x + s.radius_bottom * 0.52 + half.x + 4.0, c.y + 2.0);
    let lv = levels(10, 5.0, (135.0 * FT - 5.0) / 9.0);
    let tier = Tier {
        outline: rect(centre, half),
        floors: [0, 10],
    };
    let grid = Bays {
        bay: 2.4,
        window_w: 1.55,
        window_h: 1.55,
        sill: 1.1,
        end: 0.5,
        depth: 0.5,
        reveal: 0.22,
        lights: 1,
        rows: 1,
        pier: Stuff::Limestone,
        pier_tint: 0.0,
        spandrel: Stuff::Limestone,
        spandrel_tint: 0.0,
        spandrel_out: 0.0,
        frame: Stuff::Aluminium,
        glass: None,
        cut: None,
    };
    let style = move |fl: usize, _: usize, _: &Tier| {
        if fl == 0 {
            Floor::Blank(Stuff::Limestone, 0.0, 0.5)
        } else {
            Floor::Bays(grid)
        }
    };
    let t = m.tint;
    m.tint = 0.0;
    lay_tiers(m, &mut kit, &[tier], &lv, &style, Stuff::Limestone);
    m.tint = t;
}

pub fn guggenheim_museum() -> Result<BuildingModel, SkylineError> {
    guggenheim(&GuggenheimSpec::default()).map(|r| r.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guggenheim_meets_published_measures() {
        let (m, f) = guggenheim(&GuggenheimSpec::default()).unwrap();
        // ramp of 1,416 ft at 5 % (Wikipedia, "Solomon R. Guggenheim Museum")
        assert!(
            (f.ramp_length / (1416.0 * FT) - 1.0).abs() < 0.02,
            "{}",
            f.ramp_length
        );
        assert!((f.rise / (1416.0 * FT * 0.05) - 1.0).abs() < 0.02);
        // skylight about 95 ft up; 70 sections; twelve ribs a turn
        assert!((f.dome_top / (95.0 * FT) - 1.0).abs() < 0.02);
        assert_eq!(f.sections, 70);
        assert!(
            (f.ribs as f64 / (f.turns * 12.0) - 1.0).abs() < 0.1,
            "{} ribs, {} turns",
            f.ribs,
            f.turns
        );
        // about 100 ft across at the bottom and 128 ft at the top
        assert!((f.radius_bottom * 2.0 / (100.0 * FT) - 1.0).abs() < 0.02);
        assert!((f.radius_top * 2.0 / (128.0 * FT) - 1.0).abs() < 0.02);
        // demolish-anything: the concrete pours bear, glass and parapets hang; a storey on every
        // piece; no bearing pour longer than 14 m
        let bearing = m.pieces.iter().filter(|p| p.bears).count();
        assert!(m.pieces.len() < 60_000);
        assert!(bearing > 500 && bearing <= 20_000, "{bearing} bearing");
        assert!(
            m.pieces
                .iter()
                .all(|p| (p.storey as usize) < m.storeys.len())
        );
        for b in m.boxes().iter().filter(|b| b.bears) {
            assert!(
                b.half.max_element() * 2.0 < 14.0,
                "{:?} {} m at {}",
                b.stuff,
                b.half.max_element() * 2.0,
                b.center
            );
        }
        // the ramp rises to the sixth level: five and a bit turns
        assert!(f.turns > 4.8 && f.turns < 5.8, "{}", f.turns);
    }

    #[test]
    fn guggenheim_scales_and_repeats() {
        for k in [0.6, 1.4] {
            let s = GuggenheimSpec {
                ramp_length: 1416.0 * FT * k,
                radius_bottom: 50.0 * FT * k,
                radius_top: 64.0 * FT * k,
                width_bottom: 25.0 * FT * k,
                width_top: 32.0 * FT * k,
                ..Default::default()
            };
            assert!(guggenheim(&s).is_ok());
        }
        let a = guggenheim(&GuggenheimSpec::default()).unwrap().0;
        let b = guggenheim(&GuggenheimSpec::default()).unwrap().0;
        assert_eq!(a.pieces, b.pieces);
        assert!(
            guggenheim(&GuggenheimSpec {
                slope: 0.0,
                ..Default::default()
            })
            .is_err()
        );
    }
}
