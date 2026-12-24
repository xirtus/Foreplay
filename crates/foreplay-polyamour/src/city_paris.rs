// SPDX-License-Identifier: MPL-2.0
//! Paris: the Haussmann apartment house and rows of them (`foreplay-polyamour::city_paris`).
//!
//! Licensed under `MPL-2.0`.
//!
//! [`haussmann`]: one "immeuble de rapport" of the Second Empire boulevards. The rules come from
//! the building regulations of 1859 as summed up in public histories (e.g. English Wikipedia,
//! "Haussmann's renovation of Paris"): faces of cut cream limestone; ground floor and entresol with
//! deep joints; a balcony along the second floor (the "étage noble"), less ornate third and fourth
//! floors, a plain continuous balcony on the fifth; a mansard roof inside 45 degrees with dormers;
//! balconies and cornices of neighbours in line. Storey heights, bay widths and window sizes are
//! estimates from photographs of the Boulevard Haussmann and Rue de Rivoli fronts: storeys of
//! about 4.0, 2.7, 3.2, 3.0, 2.9 and 2.75 m, bays about 2.75 m, the main cornice near 19 m.
//! The street face is `z = 0` looking along +Z; `x` runs from 0 to the width; Y = 0 is the pavement.

use crate::building_model::{BuildingModel, Storey, Stuff};
use crate::building_openings::OpeningHead;
use crate::building_trim::{TrimPart, cornice_profile, join, panel_door, plate, scroll_bracket, soft_box, tube};
use crate::city_street::*;
use crate::classical::{ClassicalError, check_count, check_size, quarter};
use crate::classical_run::modillion;
use crate::classical_wall::{AshlarSpec, Blocks, Face, Hole, Hood, ashlar, hood, surround};
use crate::iron_glass::railing_panel;
use bevy_math::{DMat3, DVec2, DVec3};

/// One Haussmann house. Sizes in metres.
#[derive(Clone, Debug, PartialEq)]
pub struct HaussmannSpec {
    pub bays: u32,
    pub bay: f64,
    /// From the street face to the back wall.
    pub depth: f64,
    /// Ground floor, entresol, second (noble), third, fourth and fifth floors.
    pub storeys: [f64; 6],
    /// Bay of the carriage door; the others have shops.
    pub door: Option<u32>,
    pub noble_hood: Hood,
    /// Second row of small dormers high in the roof.
    pub attic_dormers: bool,
    /// Ends of the row: the party wall stands bare on that side.
    pub bare: [bool; 2],
    pub seed: u32,
    pub stuff: Stuff,
}

impl Default for HaussmannSpec {
    fn default() -> Self {
        Self {
            bays: 5,
            bay: 2.75,
            depth: 14.0,
            storeys: [4.0, 2.7, 3.2, 3.0, 2.9, 2.75],
            door: Some(2),
            noble_hood: Hood::Triangular,
            attic_dormers: false,
            bare: [false, false],
            seed: 1,
            stuff: Stuff::Limestone,
        }
    }
}

/// Heights that follow from the spec.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaussmannPlan {
    /// Floor level of each storey, then the top of the fifth.
    pub floors: [f64; 7],
    /// Top of the main cornice, where the roof starts.
    pub eaves: f64,
    /// Top of the steep lower slope of the roof, and of the ridge.
    pub break_line: f64,
    pub ridge: f64,
    pub width: f64,
}

const BRISIS: f64 = 1.13; // about 65 degrees: the steep slope rises 2.13 m for each metre in
const BRISIS_RISE: f64 = 3.3;
const TERRASSON: f64 = 0.21; // about 12 degrees

impl HaussmannSpec {
    fn check(&self) -> Result<(), ClassicalError> {
        check_count("bays", self.bays, 2, 14)?;
        check_size("bay", self.bay, 2.0, 4.0)?;
        check_size("depth", self.depth, 8.0, 30.0)?;
        for (i, h) in self.storeys.iter().enumerate() {
            check_size(["ground", "entresol", "second", "third", "fourth", "fifth"][i], *h, 2.3, 5.5)?;
        }
        if let Some(d) = self.door {
            check_count("door", d + 1, 1, self.bays)?;
        }
        Ok(())
    }
    pub fn plan(&self) -> HaussmannPlan {
        let mut floors = [0.0; 7];
        for i in 0..6 {
            floors[i + 1] = floors[i] + self.storeys[i];
        }
        let eaves = floors[6] + 0.9;
        let break_line = eaves + BRISIS_RISE;
        let run = self.depth * 0.5 - BRISIS_RISE / (BRISIS * 2.0) - 0.25;
        HaussmannPlan {
            floors,
            eaves,
            break_line,
            ridge: break_line + run * TERRASSON,
            width: f64::from(self.bays) * self.bay,
        }
    }
}

/// Roof section from the street face to the ridge: (z, y) points.
fn roof_line(s: &HaussmannSpec, p: &HaussmannPlan) -> Vec<DVec2> {
    let z0 = -0.25;
    let z1 = z0 - BRISIS_RISE / (BRISIS * 2.0);
    vec![v2(z0, p.eaves), v2(z1, p.break_line), v2(-s.depth * 0.5, p.ridge)]
}

/// One dormer standing on the steep slope at `x`, its sill `sill` above the eaves line.
fn dormer(m: &mut BuildingModel, s: &HaussmannSpec, p: &HaussmannPlan, x: f64, w: f64, h: f64, sill: f64, kit: &Kit, head: Hood) -> f64 {
    let st = s.stuff;
    let y = p.eaves + sill;
    // front face of the dormer, a little in front of the slope where the sill meets it
    let zf = -0.25 - sill / (BRISIS * 2.0) + 0.12;
    let b = m.bears;
    // stone cheeks and lintel round the window, with a pediment
    let sr = 0.13;
    let mut body = soft_box(v3(-w * 0.5 - sr, -0.18, -0.9), v3(-w * 0.5, h, 0.0), 0.01);
    join(&mut body, &soft_box(v3(w * 0.5, -0.18, -0.9), v3(w * 0.5 + sr, h, 0.0), 0.01));
    join(&mut body, &soft_box(v3(-w * 0.5 - sr, h, -0.9), v3(w * 0.5 + sr, h + 0.22, 0.02), 0.01));
    join(&mut body, &soft_box(v3(-w * 0.5 - sr - 0.04, -0.24, -0.6), v3(w * 0.5 + sr + 0.04, -0.06, 0.06), 0.01));
    let id = m.shape(body, st);
    m.bears = true;
    m.stand(id, v3(x, y, zf), 0.0);
    m.bears = false;
    let hd = m.shape(hood(w * 0.5 + sr + 0.06, head), st);
    m.stand(hd, v3(x, y + h + 0.2, zf), 0.0);
    kit.put(m, v3(x, y, zf - 0.04));
    // zinc roof of the dormer running back into the slope
    let back = 1.6;
    let roof = soft_box(v3(-w * 0.5 - sr - 0.05, 0.0, -back), v3(w * 0.5 + sr + 0.05, 0.05, 0.0), 0.004);
    let r = m.shape(roof, Stuff::Zinc);
    m.place(r, v3(x, y + h + 0.42, zf - 0.08), DMat3::from_rotation_x(-0.08), DVec3::ONE);
    m.bears = b;
    y + h + 0.5
}

/// What shows on a party wall that no neighbour hides: a coat of plaster as thick as a brick with
/// the small windows of the stairs and closets cut into it wherever they were needed, chimney
/// flues on their way up to the stack, a rain pipe, and the zinc over the ledge where the coat ends.
fn bare_side(m: &mut BuildingModel, blocks: &mut Blocks, s: &HaussmannSpec, p: &HaussmannPlan, right: bool) {
    const COAT: f64 = 0.16;
    let mut dice = Dice(s.seed.wrapping_mul(1_640_531_527) ^ if right { 0x7a31 } else { 0x19c5 });
    let (d, f, out) = (s.depth, &p.floors, if right { DVec3::X } else { DVec3::NEG_X });
    let edge = if right { p.width } else { 0.0 };
    let face = Face::Flat { origin: v3(edge + out.x * COAT, 0.0, if right { 0.0 } else { -d }), out };
    let along = |z: f64| if right { -z } else { d + z };
    let bears = std::mem::replace(&mut m.bears, false);

    // the stack stands over the middle of the wall; the stairs are behind it, towards the yard
    let stairs = -d * 0.5 - dice.span(2.7, 3.6);
    let mut holes = Vec::new();
    let mut open = |z: f64, y: f64, w: f64, h: f64| {
        let u = along(z);
        holes.push(Hole { u: [u - w * 0.5, u + w * 0.5], y: [y, y + h] });
    };
    if dice.next() < 0.8 {
        for k in 1..6 {
            // halfway between two floors, as the landings are; some were walled up again
            if dice.next() < 0.85 {
                open(stairs, f[k] - 0.75, 0.82, 1.45);
            }
        }
    }
    let closets = -d * 0.5 + dice.span(2.6, 3.4);
    for k in 1..6 {
        if dice.next() < 0.42 {
            open(closets + dice.span(-0.35, 0.35), f[k] + dice.span(1.0, 1.3), 0.62, dice.span(0.7, 1.05));
        }
    }
    let coat = AshlarSpec { thick: COAT + 0.02, course: 30.0, length: 30.0, edge: 0.0, stuff: Stuff::Plaster };
    ashlar(m, blocks, &face, [0.3, d - 0.3], [0.0, p.eaves], &holes, &coat);
    for h in &holes {
        let (u, w, high) = ((h.u[0] + h.u[1]) * 0.5, h.u[1] - h.u[0], h.y[1] - h.y[0]);
        for (stuff, mesh) in casement(w, high, 2, -0.075) {
            let id = m.shape(mesh, stuff);
            face.put(m, id, u, h.y[0], 0.0);
        }
        let sill = m.shape(soft_box(v3(-w * 0.5 - 0.07, -0.07, -0.1), v3(w * 0.5 + 0.07, 0.0, 0.06), 0.008), s.stuff);
        face.put(m, sill, u, h.y[0], 0.0);
    }

    // flues: each hearth has its own, and they start on the floor of that hearth
    for k in 0..4 {
        let from = f[1 + dice.pick(4)] + dice.span(0.2, 0.9);
        let (z, wide) = (-d * 0.5 - 1.2 + 0.8 * f64::from(k), dice.span(0.42, 0.56));
        let flue = m.shape(soft_box(v3(-wide * 0.5, 0.0, -COAT), v3(wide * 0.5, p.break_line - 0.15 - from, dice.span(0.07, 0.13)), 0.02), Stuff::Plaster);
        face.put(m, flue, along(z), from, 0.0);
    }
    let ledge = m.shape(soft_box(v3(-d * 0.5 + 0.3, 0.0, -COAT - 0.05), v3(d * 0.5 - 0.3, 0.035, 0.045), 0.006), Stuff::Zinc);
    face.put(m, ledge, d * 0.5, p.eaves, 0.0);

    // the rain pipe, with a shoe at its foot and a collar on every floor
    let z = -d + 0.85;
    let at = |z: f64, y: f64, o: f64| face.at(along(z), y, o).0;
    let pipe = tube(&[at(z, p.eaves + 0.05, -0.02), at(z, p.eaves - 0.25, 0.10), at(z, 0.35, 0.10), at(z, 0.12, 0.17)], 0.05, 8);
    m.once(pipe, Stuff::CastIron);
    let collar = m.shape(soft_box(v3(-0.075, 0.0, 0.0), v3(0.075, 0.07, 0.165), 0.01), Stuff::CastIron);
    for y in &f[1..6] {
        face.put(m, collar, along(z), y - 0.4, 0.0);
    }
    m.bears = bears;
}

/// Builds one Haussmann house.
pub fn haussmann(s: &HaussmannSpec) -> Result<BuildingModel, ClassicalError> {
    s.check()?;
    let p = s.plan();
    let st = s.stuff;
    let mut dice = Dice(s.seed.wrapping_mul(2_654_435_761) ^ 0x5bd1);
    let mut m = BuildingModel { bears: true, tint: dice.next() as f32, ..Default::default() };
    let mut blocks = Blocks::default();
    let (w, bay) = (p.width, s.bay);
    let f = p.floors;
    let xs: Vec<f64> = (0..s.bays).map(|i| bay * (f64::from(i) + 0.5)).collect();
    let face = Face::Flat { origin: DVec3::ZERO, out: DVec3::Z };
    let win_w = (bay * 0.45).clamp(1.05, 1.45);

    // ---- ground floor and entresol: deep-jointed stone round shops, the carriage door ----
    let mut holes = Vec::new();
    for (i, &x) in xs.iter().enumerate() {
        if s.door == Some(i as u32) {
            holes.push(Hole { u: [x - 1.32, x + 1.32], y: [0.0, f[2] - 0.75] });
        } else {
            holes.push(Hole { u: [x - bay * 0.36, x + bay * 0.36], y: [0.0, f[1] - 0.42] });
            holes.push(Hole { u: [x - win_w * 0.5, x + win_w * 0.5], y: [f[1] + 0.32, f[2] - 0.34] });
        }
    }
    let base = AshlarSpec { thick: 0.55, course: 0.45, length: 1.35, edge: 0.034, stuff: st };
    ashlar(&mut m, &mut blocks, &face, [0.0, w], [0.0, f[2]], &holes, &base);
    let shop: Vec<(Stuff, _)> = shop_front(bay * 0.72, f[1] - 0.42, -0.18);
    let mut shop_kit = Kit::default();
    shop_kit.add(&mut m, shop, DVec3::ZERO);
    let mut ent_kit = Kit::default();
    ent_kit.add(&mut m, casement(win_w, f[2] - 0.34 - f[1] - 0.32, 2, -0.16), DVec3::ZERO);
    for (i, &x) in xs.iter().enumerate() {
        if s.door == Some(i as u32) {
            let parts = panel_door(2.64, f[2] - 0.75, OpeningHead::Flat, f[2] - 1.6, -0.22);
            for (t, mesh) in parts {
                let stuff = match t {
                    TrimPart::Glass => Stuff::Glass,
                    TrimPart::Brass => Stuff::Bronze,
                    TrimPart::Stone => st,
                    _ => Stuff::Timber,
                };
                let b = m.bears;
                m.bears = false;
                m.once(mesh, stuff).map(|id| {
                    let q = &mut m.pieces[id as usize];
                    q.m[0][3] += x as f32;
                });
                m.bears = b;
            }
            // carved keystone over the door
            let key = plate(&[v2(-0.22, 0.0), v2(0.22, 0.0), v2(0.3, 0.75), v2(-0.3, 0.75)], -0.1, 0.09, 0.012);
            let k = m.shape(key, st);
            m.stand(k, v3(x, f[2] - 0.78, 0.0), 0.0);
        } else {
            shop_kit.put(&mut m, v3(x, 0.0, 0.0));
            ent_kit.put(&mut m, v3(x, f[1] + 0.32, 0.0));
        }
    }
    // band over the entresol, under the balcony
    let mut belt = vec![v2(-0.3, 0.0), v2(0.06, 0.0), v2(0.06, 0.16), v2(0.10, 0.2), v2(0.10, 0.28), v2(-0.3, 0.28)];
    moulding(&mut m, &belt, [0.0, w], f[2] - 0.28, 0.0, 1.4, st);

    // ---- upper floors: smooth stone round tall windows ----
    let mut holes = Vec::new();
    let tall = |k: usize| f[k + 1] - f[k] - 0.62;
    for k in 2..6 {
        for &x in &xs {
            holes.push(Hole { u: [x - win_w * 0.5, x + win_w * 0.5], y: [f[k] + 0.04, f[k] + 0.04 + tall(k)] });
        }
    }
    let upper = AshlarSpec { thick: 0.5, course: 0.5, length: 1.25, edge: 0.007, stuff: st };
    ashlar(&mut m, &mut blocks, &face, [0.0, w], [f[2], f[6]], &holes, &upper);
    for k in 2..6 {
        let h = tall(k);
        let mut kit = Kit::default();
        kit.add(&mut m, casement(win_w, h, if h > 2.4 { 4 } else { 3 }, -0.16), DVec3::ZERO);
        let sr = if k == 2 { 0.17 } else { 0.13 };
        kit.add(&mut m, vec![(st, surround(win_w, h, sr))], DVec3::ZERO);
        let head = match k {
            2 => s.noble_hood,
            3 => Hood::Flat,
            _ => Hood::None,
        };
        if head != Hood::None {
            kit.add(&mut m, vec![(st, hood(win_w * 0.5 + sr + 0.13, head))], v3(0.0, h + sr - 0.02, 0.0));
        }
        if k == 3 || k == 4 {
            // iron guard across the lower part of the window
            kit.add(&mut m, vec![(Stuff::WroughtIron, railing_panel(win_w - 0.04, 0.95, 1))], v3(-win_w * 0.5 + 0.02, 0.0, 0.02));
        }
        for &x in &xs {
            kit.put(&mut m, v3(x, f[k] + 0.04, 0.0));
        }
        if k == 3 || k == 4 {
            belt = vec![v2(-0.3, 0.0), v2(0.05, 0.0), v2(0.05, 0.12), v2(0.08, 0.15), v2(0.08, 0.2), v2(-0.3, 0.2)];
            moulding(&mut m, &belt, [0.0, w], f[k] - 0.2, 0.0, 1.4, st);
        }
    }

    // ---- balconies on the second and fifth floors, on scroll consoles ----
    for (k, deep, rail_level) in [(2usize, 0.82, 0u32), (5usize, 0.62, 1u32)] {
        let y = f[k];
        let mut edge = vec![v2(-0.4, -0.22), v2(deep - 0.08, -0.22)];
        edge.extend(quarter(v2(deep - 0.08, -0.22), v2(deep, -0.14), false));
        edge.extend([v2(deep, -0.04), v2(deep - 0.03, 0.0), v2(-0.4, 0.0)]);
        moulding(&mut m, &edge, [-0.02, w + 0.02], y, 0.0, 1.5, st);
        let (cw, ch) = if k == 2 { (0.28, 0.62) } else { (0.2, 0.42) };
        let c = m.shape(scroll_bracket(cw, ch, deep - 0.12), st);
        let mut at: Vec<f64> = (0..=s.bays).map(|i| bay * f64::from(i)).collect();
        if let Some(first) = at.first_mut() {
            *first += 0.3;
        }
        if let Some(last) = at.last_mut() {
            *last -= 0.3;
        }
        for x in at {
            m.stand(c, v3(x, y - 0.22 - ch, 0.0), 0.0);
        }
        let b = m.bears;
        m.bears = false;
        let panel = m.shape(railing_panel(bay - 0.002, 1.0, rail_level), Stuff::WroughtIron);
        for i in 0..s.bays {
            m.stand(panel, v3(bay * f64::from(i) + 0.001, y, deep - 0.09), 0.0);
        }
        m.bears = b;
    }

    // ---- main cornice with modillions ----
    let cp = cornice_profile(0.62, 0.9);
    moulding(&mut m, &cp, [-0.02, w + 0.02], f[6], 0.0, 1.5, st);
    let md = m.shape(modillion(0.12, 0.2, 0.36), st);
    let n = (w / 0.62).round().max(1.0) as usize;
    let b = m.bears;
    m.bears = false;
    for i in 0..n {
        m.stand(md, v3(w * (i as f64 + 0.5) / n as f64, f[6] + 0.56, 0.0), 0.0);
    }
    m.bears = b;

    // ---- walls behind: party walls, back wall, floors ----
    let line = roof_line(s, &p);
    let party = |m: &mut BuildingModel, x: f64| {
        // outline in (z, y) going up the front, over the roof and down the back
        let mut o = vec![v2(-0.45, 0.0), v2(-0.45, p.eaves)];
        o.extend(line.iter().skip(1).copied());
        o.extend(line.iter().rev().skip(1).map(|q| v2(-s.depth - q.x, q.y)));
        o.push(v2(-s.depth + 0.45, 0.0));
        // counter-clockwise, or the plate has no faces
        let o: Vec<DVec2> = o.iter().rev().map(|q| v2(-q.x, q.y)).collect();
        let mesh = plate(&o, -0.2, 0.2, 0.01);
        let id = m.shape(mesh, Stuff::Plaster);
        m.place(id, v3(x, 0.0, 0.0), DMat3::from_cols(DVec3::NEG_Z, DVec3::Y, DVec3::X), DVec3::ONE);
    };
    party(&mut m, 0.2);
    party(&mut m, w - 0.2);
    for (side, bare) in s.bare.into_iter().enumerate() {
        if bare {
            bare_side(&mut m, &mut blocks, s, &p, side == 1);
        }
    }
    let backs = AshlarSpec { thick: 0.45, course: 1.0, length: 3.2, edge: 0.0, stuff: Stuff::Plaster };
    let back_face = Face::Flat { origin: v3(w, 0.0, -s.depth), out: DVec3::NEG_Z };
    ashlar(&mut m, &mut blocks, &back_face, [0.0, w], [0.0, p.eaves], &[], &backs);
    for k in 0..6 {
        m.storeys.push(Storey {
            outline: vec![v2(0.4, 0.55), v2(w - 0.4, 0.55), v2(w - 0.4, s.depth - 0.5), v2(0.4, s.depth - 0.5)],
            holes: vec![],
            elevation: f[k],
            height: f[k + 1] - f[k],
        });
        m.storey = k as u16;
        m.block(v3(0.4, f[k] - 0.25, -s.depth + 0.45), v3(w - 0.4, f[k], -0.55), 0.005, Stuff::Plaster);
        m.bears = false;
        m.block(v3(0.45, f[k] + 0.02, -s.depth + 0.6), v3(w - 0.45, f[k + 1] - 0.3, -0.75), 0.0, Stuff::Dark);
        m.bears = true;
    }
    m.storey = 5;

    // ---- roof: zinc on a steep lower slope with dormers, a low slope to the ridge ----
    let mut dk = Kit::default();
    let (dw, dh) = (win_w * 0.8, 1.55);
    dk.add(&mut m, casement(dw, dh, 3, 0.0), DVec3::ZERO);
    let mut gaps = Vec::new();
    for (i, &x) in xs.iter().enumerate() {
        let head = if i % 2 == 0 { Hood::Segmental } else { Hood::Triangular };
        let head = if s.seed % 3 == 0 { Hood::Segmental } else { head };
        let top = dormer(&mut m, s, &p, x, dw, dh, 0.45, &dk, head);
        gaps.push((x - dw * 0.5 - 0.2, x + dw * 0.5 + 0.2, top));
    }
    sheets(&mut m, [0.0, w], line[0], line[1], &gaps, false, &ZINC);
    sheets(&mut m, [0.0, w], line[1], line[2], &[], false, &ZINC);
    // back slopes: mirror the section about the middle of the depth
    let mirror = |q: DVec2| v2(-s.depth - q.x, q.y);
    sheets(&mut m, [0.0, w], mirror(line[0]), mirror(line[1]), &[], true, &ZINC);
    sheets(&mut m, [0.0, w], mirror(line[1]), mirror(line[2]), &[], true, &ZINC);
    // roll of zinc along the ridge and lead flashing on the break
    m.bears = false;
    m.block(v3(0.0, p.ridge - 0.02, -s.depth * 0.5 - 0.08), v3(w, p.ridge + 0.07, -s.depth * 0.5 + 0.08), 0.03, Stuff::Zinc);
    let z1 = line[1].x;
    m.block(v3(0.0, p.break_line - 0.05, z1 - 0.06), v3(w, p.break_line + 0.06, z1 + 0.1), 0.02, Stuff::Zinc);
    m.bears = true;
    if s.attic_dormers {
        let mut sk = Kit::default();
        sk.add(&mut m, casement(0.7, 0.9, 2, 0.0), DVec3::ZERO);
        for &x in xs.iter().step_by(2) {
            let y = p.break_line + 0.1;
            let z = z1 - 0.6;
            let body = soft_box(v3(-0.48, 0.0, -1.2), v3(0.48, 1.1, 0.0), 0.01);
            let id = m.shape(body, Stuff::Zinc);
            m.stand(id, v3(x, y, z - 0.01), 0.0);
            sk.put(&mut m, v3(x, y + 0.1, z + 0.02));
        }
    }

    // ---- chimney stack on the left party wall, plastered, with clay pots ----
    let stack = |m: &mut BuildingModel, dice: &mut Dice, x: f64| {
        let (z0, z1) = (-s.depth * 0.5 - 1.7, -s.depth * 0.5 + 1.7);
        let top = p.ridge + 1.7;
        m.block(v3(x - 0.32, p.break_line - 0.2, z0), v3(x + 0.32, top, z1), 0.01, Stuff::Plaster);
        m.block(v3(x - 0.38, top, z0 - 0.06), v3(x + 0.38, top + 0.12, z1 + 0.06), 0.01, Stuff::Plaster);
        let n = 7;
        let b = m.bears;
        m.bears = false;
        for i in 0..n {
            let z = z0 + 0.25 + (z1 - z0 - 0.5) * f64::from(i) / f64::from(n - 1);
            let h = dice.span(0.45, 0.7);
            let pot = m.shape(chimney_pot(h, 0.11), Stuff::Terracotta);
            m.stand(pot, v3(x, top + 0.12, z), 0.0);
        }
        m.bears = b;
    };
    stack(&mut m, &mut dice, 0.0);
    if s.bare[1] {
        stack(&mut m, &mut dice, w);
    }
    let _ = (dice.next(), soft_box(DVec3::ZERO, DVec3::ONE, 0.0));
    Ok(m)
}

/// A row of Haussmann houses with the same storey lines, as on a boulevard.
#[derive(Clone, Debug, PartialEq)]
pub struct RowSpec {
    /// Bays of each house, left to right.
    pub houses: Vec<u32>,
    pub seed: u32,
    pub house: HaussmannSpec,
}

impl Default for RowSpec {
    fn default() -> Self {
        Self { houses: vec![4, 5, 6, 3, 5], seed: 7, house: HaussmannSpec::default() }
    }
}

/// Builds the row; the left end stands at `x = 0`.
pub fn haussmann_row(r: &RowSpec) -> Result<BuildingModel, ClassicalError> {
    let mut m = BuildingModel::default();
    let mut x = 0.0;
    let n = r.houses.len();
    let mut dice = Dice(r.seed ^ 0x9e37_79b9);
    for (i, &bays) in r.houses.iter().enumerate() {
        let hoods = [Hood::Triangular, Hood::Segmental, Hood::Flat];
        let s = HaussmannSpec {
            bays,
            door: Some(bays / 2),
            noble_hood: hoods[dice.pick(3)],
            attic_dormers: dice.next() < 0.5,
            bare: [i == 0, i + 1 == n],
            seed: r.seed.wrapping_mul(31).wrapping_add(i as u32 * 7919),
            ..r.house.clone()
        };
        let h = haussmann(&s)?;
        m.append(&h, v3(x, 0.0, 0.0), 0.0);
        x += s.plan().width;
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn house_follows_the_rules() {
        let s = HaussmannSpec::default();
        let p = s.plan();
        // main cornice near 19 m, roof inside 45 degrees from the cornice line
        assert!(p.floors[6] > 17.5 && p.floors[6] < 20.0, "{}", p.floors[6]);
        assert!(p.ridge - p.eaves < s.depth * 0.5, "roof too tall");
        let m = haussmann(&s).unwrap();
        let (lo, hi) = m.bounds().unwrap();
        assert!((hi.x - lo.x - p.width).abs() < 1.5, "width {}", hi.x - lo.x);
        assert!(hi.y > p.ridge && hi.y < p.ridge + 3.0, "top {}", hi.y);
        assert!(m.pieces.len() > 500 && m.pieces.len() < 40_000, "{} pieces", m.pieces.len());
    }

    #[test]
    fn larger_and_smaller_houses_build() {
        for bays in [2, 3, 8, 12] {
            let s = HaussmannSpec { bays, door: Some(bays / 2), storeys: [4.6, 3.1, 3.6, 3.3, 3.0, 2.8], ..Default::default() };
            haussmann(&s).unwrap();
        }
        let a = haussmann_row(&RowSpec::default()).unwrap();
        let b = haussmann_row(&RowSpec::default()).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn bare_sides_have_depth_and_keep_the_house_as_wide() {
        for seed in 0..12 {
            let plain = haussmann(&HaussmannSpec { seed, ..Default::default() }).unwrap();
            let bare = haussmann(&HaussmannSpec { seed, bare: [true, true], ..Default::default() }).unwrap();
            assert!(bare.pieces.len() > plain.pieces.len() + 20);
            let ((a, _), (b, c)) = (plain.bounds().unwrap(), bare.bounds().unwrap());
            // the stacks of the chimneys reach out furthest, on either side
            assert!((a.x - b.x).abs() < 1e-6 && (c.x + b.x - HaussmannSpec::default().plan().width).abs() < 1e-3, "{b} {c}");
        }
    }

    #[test]
    fn the_party_walls_are_solid() {
        let m = haussmann(&HaussmannSpec::default()).unwrap();
        let mut walls = 0;
        for s in m.shapes.iter().filter(|s| s.stuff == Stuff::Plaster && s.hi.y - s.lo.y > 15.0) {
            let mesh = &s.lods[0].mesh;
            let at = |i: u32| DVec3::from(mesh.vertices[i as usize].pos.map(f64::from));
            let volume = mesh.indices.chunks_exact(3).map(|t| at(t[0]).dot(at(t[1]).cross(at(t[2]))) / 6.0).sum::<f64>();
            // 0.4 m thick, under the whole roof
            assert!(volume > 90.0, "{volume} m3");
            walls += 1;
        }
        assert_eq!(walls, 2);
    }
}

/// Paris's landmarks and streets, for [`crate::landmark_set::SETS`].
pub const SET: &[crate::landmark_set::Landmark] = &[
    crate::landmark_set::Landmark {
        id: "haussmann_row",
        name: "Haussmann apartment row",
        place: "Paris",
        year: 1860,
        style: "Haussmannian",
        build: || crate::landmark_set::built(haussmann_row(&RowSpec::default())),
    },
    crate::landmark_set::Landmark {
        id: "eiffel_tower",
        name: "Eiffel Tower",
        place: "Paris",
        year: 1889,
        style: "Wrought iron lattice",
        build: || crate::landmark_set::built(crate::city_eiffel::eiffel_tower(&Default::default())),
    },
    crate::landmark_set::Landmark {
        id: "arc_de_triomphe",
        name: "Arc de Triomphe",
        place: "Paris",
        year: 1836,
        style: "Neoclassical",
        build: || crate::landmark_set::built(crate::city_arc::arc_de_triomphe(&Default::default())),
    },
];
