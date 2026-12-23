// SPDX-License-Identifier: MPL-2.0
//! Reads a vehicle from an LS-DYNA keyword deck.
//!
//! Crash laboratories publish whole vehicles this way: every panel with its thickness and
//! steel grade, and every weld. No such file ships with this crate. Point the reader at your own
//! copy; what comes out is a [`Vehicle`] in metres, kilograms and seconds.
//!
//! The reader covers the cards a vehicle needs (nodes, shells, solids, beams, parts, sections,
//! the common materials, curves, welds, rigid sets, joints) and ignores the rest.

use crate::vehicle::{Join, Matter, MatterKind, PartDef, Vehicle};
use bevy_math::Vec3;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read};

/// Why a deck could not be read.
#[derive(Debug)]
pub enum DeckError {
    Io(std::io::Error),
    /// The deck has no nodes or no shells, so there is no vehicle in it.
    Empty,
}

impl std::fmt::Display for DeckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "cannot read the deck: {e}"),
            Self::Empty => f.write_str("the deck holds no vehicle (no nodes or no shells)"),
        }
    }
}

impl std::error::Error for DeckError {}

impl From<std::io::Error> for DeckError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Fixed-width field `k` of a card with `w`-column fields.
fn field(card: &str, k: usize, w: usize) -> &str {
    let b = card.as_bytes();
    let (s, e) = ((k * w).min(b.len()), ((k + 1) * w).min(b.len()));
    card.get(s..e).unwrap_or("").trim()
}

fn num(s: &str) -> f64 {
    s.parse().unwrap_or(0.0)
}

fn int(s: &str) -> u32 {
    s.parse::<u32>().unwrap_or_else(|_| num(s).max(0.0) as u32)
}

#[derive(Default)]
struct Raw {
    nodes: Vec<(u32, Vec3)>,
    shells: Vec<(u32, [u32; 4])>,
    solids: Vec<(u32, [u32; 8])>,
    beams: Vec<(u32, [u32; 2])>,
    parts: Vec<(u32, String, u32, u32)>,
    thickness: HashMap<u32, f32>,
    matters: HashMap<u32, (Matter, u32)>,
    curves: HashMap<u32, Vec<[f32; 2]>>,
    tables: HashMap<u32, u32>,
    node_sets: HashMap<u32, Vec<u32>>,
    pairs: Vec<[u32; 2]>,
    rigid_sets: Vec<u32>,
    joints: Vec<Vec<u32>>,
    extra_nodes: Vec<[u32; 2]>,
    extra_sets: Vec<[u32; 2]>,
    rigid_merges: Vec<[u32; 2]>,
}

impl Raw {
    /// One keyword with all its cards.
    fn take(&mut self, kw: &str, cards: &[String]) {
        let titled = kw.ends_with("_TITLE");
        let at = |i: usize| cards.get(i).map_or("", String::as_str);
        let base = usize::from(titled);
        if kw == "*PART" {
            if cards.len() >= 2 {
                self.parts.push((
                    int(field(at(1), 0, 10)),
                    at(0).trim().to_owned(),
                    int(field(at(1), 1, 10)),
                    int(field(at(1), 2, 10)),
                ));
            }
        } else if kw.starts_with("*SECTION_SHELL") {
            self.thickness.insert(
                int(field(at(base), 0, 10)),
                num(field(at(base + 1), 0, 10)) as f32 * 1e-3,
            );
        } else if let Some(name) = kw.strip_prefix("*MAT_") {
            if !name.starts_with("ADD") {
                self.matter(name.trim_end_matches("_TITLE"), at(0), &cards[base.min(cards.len())..], titled);
            }
        } else if kw.starts_with("*DEFINE_CURVE") {
            let head = at(base);
            let or1 = |v: f64| if v == 0.0 { 1.0 } else { v };
            let (sa, so) = (or1(num(field(head, 2, 10))), or1(num(field(head, 3, 10))));
            let pts = cards[(base + 1).min(cards.len())..]
                .iter()
                .map(|c| [(num(field(c, 0, 20)) * sa) as f32, (num(field(c, 1, 20)) * so) as f32])
                .collect();
            self.curves.insert(int(field(head, 0, 10)), pts);
        } else if kw.starts_with("*DEFINE_TABLE") {
            // the slowest strain rate comes first
            let first = cards[(base + 1).min(cards.len())..]
                .iter()
                .map(|c| int(field(c, 1, 20)))
                .find(|&c| c != 0);
            if let Some(c) = first {
                self.tables.insert(int(field(at(base), 0, 10)), c);
            }
        } else if kw.starts_with("*SET_NODE_LIST") {
            let ids = cards[(base + 1).min(cards.len())..]
                .iter()
                .flat_map(|c| (0..8).map(|k| int(field(c, k, 10))))
                .filter(|&n| n != 0)
                .collect();
            self.node_sets.insert(int(field(at(base), 0, 10)), ids);
        } else if kw.starts_with("*CONSTRAINED_SPOTWELD") {
            let skip = usize::from(kw.ends_with("_ID"));
            for c in cards.iter().skip(skip) {
                self.pairs.push([int(field(c, 0, 10)), int(field(c, 1, 10))]);
            }
        } else if kw.starts_with("*CONSTRAINED_NODAL_RIGID_BODY") {
            self.rigid_sets.push(int(field(at(base), 2, 10)));
        } else if kw.starts_with("*CONSTRAINED_NODE_SET") {
            self.rigid_sets.push(int(field(at(usize::from(kw.contains("_ID"))), 0, 10)));
        } else if kw.starts_with("*CONSTRAINED_JOINT") {
            let c = at(usize::from(kw.contains("_ID")));
            self.joints.push((0..6).map(|k| int(field(c, k, 10))).filter(|&n| n != 0).collect());
        } else if kw == "*CONSTRAINED_EXTRA_NODES_NODE" {
            self.extra_nodes.extend(cards.iter().map(|c| [int(field(c, 0, 10)), int(field(c, 1, 10))]));
        } else if kw == "*CONSTRAINED_EXTRA_NODES_SET" {
            self.extra_sets.extend(cards.iter().map(|c| [int(field(c, 0, 10)), int(field(c, 1, 10))]));
        } else if kw == "*CONSTRAINED_RIGID_BODIES" {
            self.rigid_merges.extend(cards.iter().map(|c| [int(field(c, 0, 10)), int(field(c, 1, 10))]));
        }
    }

    fn matter(&mut self, law: &str, title: &str, c: &[String], titled: bool) {
        let at = |i: usize, k: usize| c.get(i).map_or(0.0, |c| num(field(c, k, 10)));
        // tonnes, millimetres, newtons: density 1e12, stress 1e6
        let (rho, young, nu) = (at(0, 1) * 1e12, at(0, 2) * 1e6, at(0, 3));
        let mut m = Matter {
            name: if titled { title.trim().to_owned() } else { law.to_owned() },
            kind: MatterKind::Metal,
            density: rho as f32,
            young: young as f32,
            poisson: nu as f32,
            ..Matter::default()
        };
        let mut curve = 0;
        if law.contains("PIECEWISE_LINEAR_PLASTICITY") {
            m.yield_curve = vec![[0.0, (at(0, 4) * 1e6) as f32]];
            m.tangent = (at(0, 5) * 1e6) as f32;
            let fail = at(0, 6);
            m.fail_strain = if fail > 0.0 && fail < 10.0 { fail as f32 } else { f32::INFINITY };
            m.rate_c = at(1, 0) as f32;
            m.rate_p = at(1, 1) as f32;
            curve = at(1, 2) as u32;
            // eight strain and eight stress points may stand in for a curve
            let pts: Vec<[f32; 2]> = (0..8)
                .map(|k| [at(2, k) as f32, (at(3, k) * 1e6) as f32])
                .filter(|p| p[1] > 0.0)
                .collect();
            if curve == 0 && !pts.is_empty() {
                m.yield_curve = pts;
            }
            if young < 3e10 {
                m.kind = MatterKind::Plastic;
            }
        } else {
            m.kind = match law {
                "RIGID" => MatterKind::Rigid,
                "ELASTIC" | "ELASTIC_FLUID" => MatterKind::Elastic,
                "NULL" => MatterKind::Null,
                "SPOTWELD" => MatterKind::Weld,
                l if l.contains("RUBBER") => MatterKind::Rubber,
                l if l.contains("FOAM") => MatterKind::Foam,
                _ => MatterKind::Link,
            };
            if m.kind == MatterKind::Rubber {
                // the card gives the shear modulus and leaves the rest to the law
                m.young = (at(0, 2) * 1e6 * 2.9) as f32;
                m.poisson = 0.45;
            }
        }
        let lower = m.name.to_lowercase();
        if lower.contains("glass") || (young > 6.0e10 && young < 8.0e10 && (2400.0..2650.0).contains(&m.density)) {
            m.kind = MatterKind::Glass;
        }
        self.matters.insert(int(c.first().map_or("", |c| field(c, 0, 10))), (m, curve));
    }

    fn finish(mut self) -> Result<Vehicle, DeckError> {
        if self.nodes.is_empty() || self.shells.is_empty() {
            return Err(DeckError::Empty);
        }
        let mut v = Vehicle::default();
        let mut matter_of = HashMap::new();
        let mut keys: Vec<u32> = self.matters.keys().copied().collect();
        keys.sort_unstable();
        for k in keys {
            let Some((mut m, curve)) = self.matters.remove(&k) else { continue };
            let curve = self.tables.get(&curve).copied().unwrap_or(curve);
            if let Some(c) = self.curves.get(&curve) {
                let pts: Vec<[f32; 2]> = c.iter().map(|p| [p[0], p[1] * 1e6]).collect();
                if pts.len() > 1 && pts.iter().any(|p| p[1] > 0.0) {
                    m.yield_curve = pts;
                }
            }
            matter_of.insert(k, v.matters.len() as u32);
            v.matters.push(m);
        }
        let mut part_of = HashMap::new();
        for (id, name, section, matter) in &self.parts {
            part_of.insert(*id, v.parts.len() as u32);
            v.parts.push(PartDef {
                id: *id,
                name: name.clone(),
                thickness: self.thickness.get(section).copied().unwrap_or(0.0),
                matter: matter_of.get(matter).copied().unwrap_or(0),
            });
        }
        let top = self.nodes.iter().map(|n| n.0).max().unwrap_or(0) as usize;
        let low = self.nodes.iter().map(|n| n.0).filter(|&n| n > 0).min().unwrap_or(0) as usize;
        let mut index = vec![u32::MAX; top - low + 1];
        for (id, p) in &self.nodes {
            if *id as usize >= low {
                index[*id as usize - low] = v.nodes.len() as u32;
                v.nodes.push(*p);
            }
        }
        let node = |id: u32| -> Option<u32> {
            index.get((id as usize).checked_sub(low)?).copied().filter(|&i| i != u32::MAX)
        };
        for (p, n) in &self.shells {
            if let (Some(&p), [Some(a), Some(b), Some(c), Some(d)]) = (part_of.get(p), n.map(node)) {
                v.shells.push([a, b, c, d]);
                v.shell_part.push(p);
            }
        }
        for (p, n) in &self.solids {
            let n = n.map(node);
            if let (Some(&p), true) = (part_of.get(p), n.iter().all(Option::is_some)) {
                v.solids.push(n.map(Option::unwrap_or_default));
                v.solid_part.push(p);
            }
        }
        for (p, n) in &self.beams {
            if let (Some(&p), [Some(a), Some(b)]) = (part_of.get(p), n.map(node)) {
                v.beams.push([a, b]);
                v.beam_part.push(p);
            }
        }
        v.joins.extend(self.pairs.iter().filter_map(|p| Some(Join::Weld(vec![node(p[0])?, node(p[1])?]))));
        for s in &self.rigid_sets {
            if let Some(ids) = self.node_sets.get(s) {
                v.joins.push(Join::Weld(ids.iter().filter_map(|&n| node(n)).collect()));
            }
        }
        for j in &self.joints {
            v.joins.push(Join::Joint(j.iter().filter_map(|&n| node(n)).collect()));
        }
        let sets = self
            .extra_sets
            .iter()
            .filter_map(|e| self.node_sets.get(&e[1]).map(|s| (e[0], s.clone())))
            .chain(self.extra_nodes.iter().map(|e| (e[0], vec![e[1]])));
        for (p, ids) in sets {
            if let Some(&p) = part_of.get(&p) {
                v.joins.push(Join::Rides(p, ids.iter().filter_map(|&n| node(n)).collect()));
            }
        }
        for m in &self.rigid_merges {
            if let (Some(&a), Some(&b)) = (part_of.get(&m[0]), part_of.get(&m[1])) {
                v.joins.push(Join::Same(a, b));
            }
        }
        Ok(v)
    }
}

/// Read a deck. Lengths come out in metres, with the deck's own axes.
///
/// # Errors
/// When the stream cannot be read, or holds no nodes or shells.
pub fn read_deck(input: impl Read) -> Result<Vehicle, DeckError> {
    let mut r = BufReader::with_capacity(1 << 20, input);
    let mut raw = Raw::default();
    let (mut kw, mut cards) = (String::new(), Vec::new());
    let mut line = Vec::new();
    loop {
        line.clear();
        if r.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        let text = String::from_utf8_lossy(&line);
        let text = text.trim_end_matches(['\n', '\r']);
        match text.as_bytes().first() {
            Some(b'$') => continue,
            Some(b'*') => {
                raw.take(&kw, &cards);
                cards.clear();
                kw = text.split_whitespace().next().unwrap_or("").to_uppercase();
                continue;
            }
            _ => {}
        }
        match kw.as_str() {
            "*NODE" => {
                let at = |s: usize, e: usize| text.get(s..e.min(text.len())).unwrap_or("").trim();
                let p = Vec3::new(num(at(8, 24)) as f32, num(at(24, 40)) as f32, num(at(40, 56)) as f32);
                raw.nodes.push((int(at(0, 8)), p * 1e-3));
            }
            "*ELEMENT_SHELL" => {
                let f = |k| int(field(text, k, 8));
                raw.shells.push((f(1), [f(2), f(3), f(4), f(5)]));
            }
            "*ELEMENT_SOLID" => {
                let f = |k| int(field(text, k, 8));
                raw.solids.push((f(1), std::array::from_fn(|k| f(k + 2))));
            }
            "*ELEMENT_BEAM" => {
                let f = |k| int(field(text, k, 8));
                raw.beams.push((f(1), [f(2), f(3)]));
            }
            _ => cards.push(text.to_owned()),
        }
    }
    raw.take(&kw, &cards);
    raw.finish()
}
