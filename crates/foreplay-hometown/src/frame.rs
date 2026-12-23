// SPDX-License-Identifier: MPL-2.0
//! Turns a plan into parts: every stud, joist, wire, batt, board, pane, tile and screw line.
//!
//! Long boards and large sheets are laid as a few segments joined by their own fibre, so a stud
//! can snap in the middle and drywall can crack across a board. [`Detail`] sets how fine.

use crate::assembly::{
    DRYWALL, FLAT_ROOF, FloorAssembly, Layer, LayerRole, Material, PITCHED_ROOF, RAFTER_SPACING,
};
use crate::items::item_parts;
use crate::model::*;
use crate::parts::{BARE, Board, Frame, Owner, Part, PartKind, Shape};
use crate::pitched;
use bevy_math::{Quat, Vec3};

/// Segment sizes in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detail {
    /// Studs, joists, rafters.
    pub stick: f64,
    /// Drywall, sheathing, decks.
    pub sheet: f64,
    /// Beams, columns, slabs, core walls.
    pub heavy: f64,
}

impl Detail {
    /// Houses, seen from up close.
    pub const FINE: Self = Self { stick: 0.9, sheet: 0.61, heavy: 1.2 };
    /// Larger buildings.
    pub const COARSE: Self = Self { stick: 1.6, sheet: 1.22, heavy: 1.6 };

    #[must_use]
    pub fn for_building(b: &Building) -> Self {
        let area: f64 = b.storeys.iter().flat_map(|s| &s.outlines).map(|o| signed_area(o).abs()).sum();
        if area < 450.0 { Self::FINE } else { Self::COARSE }
    }
}

/// Builds and joins everything.
#[must_use]
pub fn build(b: &Building, detail: Detail) -> Frame {
    let mut out = pieces(b, detail);
    let ground = if b.construction == Construction::TimberFrame { -0.45 } else { 0.0 };
    out.join(ground);
    out.prune();
    out
}

/// Every part in its place, not joined yet, for those who change some of them first.
#[must_use]
pub fn pieces(b: &Building, detail: Detail) -> Frame {
    let mut k = Builder { out: Frame::default(), detail, seed: b.seed, board: 0 };
    let floor = b.construction.floor();
    for s in 0..b.storeys.len() {
        k.storey(b, s, &floor);
    }
    for r in &b.roofs {
        k.roof(b, r);
    }
    k.out
}

struct Builder {
    out: Frame,
    detail: Detail,
    seed: u64,
    board: u64,
}

/// One segment of a run: from, to, and the board it belongs to.
#[derive(Clone, Copy, Debug)]
struct Seg {
    a: f64,
    b: f64,
    ba: f64,
    bb: f64,
}

/// Cuts `lo..hi` into boards of `board` metres and those into segments of about `seg`, with
/// extra cuts at `at`.
fn segments(lo: f64, hi: f64, board: f64, seg: f64, at: &[f64]) -> Vec<Seg> {
    let mut out = Vec::new();
    if hi - lo < 1e-4 {
        return out;
    }
    let boards = ((hi - lo) / board - 1e-6).ceil().max(1.0) as usize;
    for i in 0..boards {
        let (ba, bb) = (lo + i as f64 * board, (lo + (i + 1) as f64 * board).min(hi));
        let n = ((bb - ba) / seg - 0.25).ceil().max(1.0) as usize;
        let mut cuts: Vec<f64> = (0..=n).map(|k| ba + (bb - ba) * k as f64 / n as f64).collect();
        for &c in at {
            if c > ba + 1e-4 && c < bb - 1e-4 {
                if cuts.iter().any(|o| (o - c).abs() < 1e-6) {
                    continue;
                }
                // move a nearby regular cut instead of leaving a sliver
                let near = (1..n)
                    .find(|&k| (cuts[k] - c).abs() < seg * 0.3 && !at.iter().any(|&o| (o - cuts[k]).abs() < 1e-6));
                match near {
                    Some(k) => cuts[k] = c,
                    None => cuts.push(c),
                }
            }
        }
        cuts.sort_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
        out.extend(cuts.windows(2).map(|c| Seg { a: c[0], b: c[1], ba, bb }));
    }
    out
}

/// Local axes of a wall or roof slope: u along, v across, w up the surface.
#[derive(Clone, Copy, Debug)]
struct Axes {
    origin: [f64; 3],
    rotation: Quat,
}

impl Axes {
    fn wall(w: &Wall, z: f64) -> Self {
        let yaw = (w.b[1] - w.a[1]).atan2(w.b[0] - w.a[0]);
        Self { origin: [w.a[0], w.a[1], z], rotation: Quat::from_rotation_z(yaw as f32) }
    }
    const fn world() -> Self {
        Self { origin: [0.0; 3], rotation: Quat::IDENTITY }
    }
    fn at(&self, p: [f64; 3]) -> Vec3 {
        let o = Vec3::new(self.origin[0] as f32, self.origin[1] as f32, self.origin[2] as f32);
        o + self.rotation * Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32)
    }
}

/// What a new part is, apart from where.
#[derive(Clone, Copy, Debug)]
struct Kind {
    kind: PartKind,
    shape: Shape,
    material: Material,
    paint: [f32; 3],
}

fn kind(kind: PartKind, material: Material) -> Kind {
    Kind { kind, shape: Shape::Box, material, paint: BARE }
}

impl Builder {
    fn new_board(&mut self) -> u32 {
        self.board += 1;
        (mix(self.seed ^ self.board.wrapping_mul(0x9e37)) >> 32) as u32
    }

    /// A box between two corners in `ax`, cut from the board between the other two.
    #[allow(clippy::too_many_arguments)]
    fn piece(&mut self, ax: &Axes, k: Kind, lo: [f64; 3], hi: [f64; 3], blo: [f64; 3], bhi: [f64; 3], seed: u32, owner: Owner) {
        let mid = |a: [f64; 3], b: [f64; 3]| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0];
        let size = |a: [f64; 3], b: [f64; 3]| Vec3::new((b[0] - a[0]) as f32, (b[1] - a[1]) as f32, (b[2] - a[2]) as f32);
        let half = size(lo, hi) / 2.0;
        if half.min_element() < 2.0e-4 {
            return;
        }
        let (c, bc) = (mid(lo, hi), mid(blo, bhi));
        self.out.parts.push(Part {
            own: 0,
            kind: k.kind,
            shape: k.shape,
            material: k.material,
            center: ax.at(c),
            rotation: ax.rotation,
            half,
            fill: 0.0,
            board: Board { size: size(blo, bhi), offset: size(bc, c), seed },
            paint: k.paint,
            owner,
        });
    }

    /// One uncut box.
    fn block(&mut self, ax: &Axes, k: Kind, lo: [f64; 3], hi: [f64; 3], owner: Owner) {
        let seed = self.new_board();
        self.piece(ax, k, lo, hi, lo, hi, seed, owner);
    }

    /// A stick along `axis` in boards of 4.9 m, cut into segments.
    fn stick(&mut self, ax: &Axes, k: Kind, axis: usize, lo: [f64; 3], hi: [f64; 3], owner: Owner) {
        let seg = match k.kind {
            PartKind::Beam | PartKind::Column | PartKind::CoreWall => self.detail.heavy,
            _ => self.detail.stick,
        };
        let mut seed = 0;
        let mut last = f64::MIN;
        for s in segments(lo[axis], hi[axis], 4.9, seg, &[]) {
            if s.ba != last {
                seed = self.new_board();
                last = s.ba;
            }
            let (mut l, mut h, mut bl, mut bh) = (lo, hi, lo, hi);
            l[axis] = s.a;
            h[axis] = s.b;
            bl[axis] = s.ba;
            bh[axis] = s.bb;
            self.piece(ax, k, l, h, bl, bh, seed, owner);
        }
    }

    /// A layer of sheets over `u` and `w` (axes 0 and 2, or 0 and 1), leaving out `holes`.
    #[allow(clippy::too_many_arguments)]
    fn sheets(&mut self, ax: &Axes, k: Kind, flat: bool, lo: [f64; 3], hi: [f64; 3], board: [f64; 2], seg: f64, holes: &[(P2, P2)], owner: &dyn Fn(P2) -> Option<(Owner, [f32; 3])>) {
        let (u, w) = if flat { (0, 1) } else { (0, 2) };
        let cu: Vec<f64> = holes.iter().flat_map(|h| [h.0[0], h.1[0]]).collect();
        let cw: Vec<f64> = holes.iter().flat_map(|h| [h.0[1], h.1[1]]).collect();
        let us = segments(lo[u], hi[u], board[0], seg, &cu);
        let ws = segments(lo[w], hi[w], board[1], seg, &cw);
        let mut seeds = std::collections::HashMap::new();
        for su in &us {
            for sw in &ws {
                let c = [(su.a + su.b) / 2.0, (sw.a + sw.b) / 2.0];
                if holes.iter().any(|h| c[0] > h.0[0] && c[0] < h.1[0] && c[1] > h.0[1] && c[1] < h.1[1]) {
                    continue;
                }
                let Some((own, paint)) = owner(c) else { continue };
                let seed = *seeds.entry((mm(su.ba), mm(sw.ba))).or_insert_with(|| self.new_board());
                let (mut l, mut h, mut bl, mut bh) = (lo, hi, lo, hi);
                (l[u], h[u], bl[u], bh[u]) = (su.a, su.b, su.ba, su.bb);
                (l[w], h[w], bl[w], bh[w]) = (sw.a, sw.b, sw.ba, sw.bb);
                self.piece(ax, Kind { paint, ..k }, l, h, bl, bh, seed, own);
            }
        }
    }

    /// A flat layer inside `outline`: whole sheets, and along slanted walls strips that follow
    /// them.
    #[allow(clippy::too_many_arguments)]
    fn flat(&mut self, k: Kind, outline: &[P2], grow: f64, z: [f64; 2], board: [f64; 2], seg: f64, holes: &[(P2, P2)], own: Owner) {
        let ax = Axes::world();
        let (lo, hi) = bounds(outline);
        let (a, b) = ([lo[0] - grow, lo[1] - grow, z[0]], [hi[0] + grow, hi[1] + grow, z[1]]);
        if outline.len() == 4 && slanted(outline).is_none() {
            self.sheets(&ax, k, true, a, b, board, seg, holes, &|_| Some((own, k.paint)));
            return;
        }
        let near = |p: P2| {
            let edge = (0..outline.len()).map(|i| off_edge(outline[i], outline[(i + 1) % outline.len()], p)).fold(f64::MAX, f64::min);
            if inside(outline, p) { edge > -grow - 1e-6 } else { edge < grow + 1e-6 }
        };
        let cu: Vec<f64> = holes.iter().flat_map(|h| [h.0[0], h.1[0]]).chain(outline.iter().map(|p| p[0])).collect();
        let cw: Vec<f64> = holes.iter().flat_map(|h| [h.0[1], h.1[1]]).chain(outline.iter().map(|p| p[1])).collect();
        for su in segments(a[0], b[0], board[0], seg, &cu) {
            for sw in segments(a[1], b[1], board[1], seg, &cw) {
                let c = [(su.a + su.b) / 2.0, (sw.a + sw.b) / 2.0];
                if holes.iter().any(|h| c[0] > h.0[0] && c[0] < h.1[0] && c[1] > h.0[1] && c[1] < h.1[1]) {
                    continue;
                }
                let corners = [[su.a, sw.a], [su.b, sw.a], [su.b, sw.b], [su.a, sw.b]];
                let seed = self.new_board();
                if corners.iter().all(|&p| near(p)) {
                    self.piece(&ax, k, [su.a, sw.a, z[0]], [su.b, sw.b, z[1]], [su.ba, sw.ba, z[0]], [su.bb, sw.bb, z[1]], seed, own);
                    continue;
                }
                let n = ((sw.b - sw.a) / 0.10).ceil().max(1.0) as usize;
                for i in 0..n {
                    let (y0, y1) = (sw.a + (sw.b - sw.a) * i as f64 / n as f64, sw.a + (sw.b - sw.a) * (i + 1) as f64 / n as f64);
                    // the stretches of this strip that lie inside at both its edges
                    let m = 24;
                    let mut from = None;
                    for j in 0..=m + 1 {
                        let x = su.a + (su.b - su.a) * f64::from(j.min(m)) / f64::from(m);
                        if j <= m && near([x, y0]) && near([x, y1]) {
                            from.get_or_insert(x);
                            continue;
                        }
                        let to = if j > m { su.b } else { x - (su.b - su.a) / f64::from(m) };
                        if let Some(from) = from.take().filter(|f| to - f > 0.02) {
                            self.piece(&ax, k, [from, y0, z[0]], [to, y1, z[1]], [su.ba, sw.ba, z[0]], [su.bb, sw.bb, z[1]], seed, own);
                        }
                    }
                }
            }
        }
    }

    fn storey(&mut self, b: &Building, s: usize, floor: &FloorAssembly) {
        let st = &b.storeys[s];
        let own = Owner { storey: s as u16, ..Default::default() };
        self.floor(b, s, floor);
        // underside of the floor above, and of the roof on the last storey
        let last = s + 1 == b.storeys.len();
        let structure = match b.construction {
            Construction::TimberFrame => floor.deck_thickness + floor.joist_depth + FINISH,
            _ => floor.deck_thickness,
        };
        let top = if last && b.construction == Construction::TimberFrame { st.height } else { st.height - structure };
        for w in &st.walls {
            self.wall(b, s, w, top, floor);
        }
        if b.construction != Construction::TimberFrame {
            self.skeleton(b, s, floor);
        }
        if b.construction == Construction::TimberFrame {
            self.lintels(b, s, floor);
        }
        for stair in &st.stairs {
            self.stairs(b, st, stair, own);
        }
        let below = if last && b.construction == Construction::TimberFrame {
            st.height - 0.001
        } else {
            st.height - floor.depth
        };
        self.ceilings(b, s, st, below, floor, top);
        self.services(b, st, s, below, top);
        for r in &st.rooms {
            for i in &r.items {
                let owner = Owner { room: r.id, item: i.id, ..own };
                let mut i = *i;
                i.position[2] += st.elevation;
                for mut p in item_parts(&i) {
                    p.owner = owner;
                    self.out.parts.push(p);
                }
            }
        }
    }

    /// Deck, joists and finish under a storey.
    fn floor(&mut self, b: &Building, s: usize, f: &FloorAssembly) {
        let st = &b.storeys[s];
        let own = Owner { storey: s as u16, ..Default::default() };
        let z = st.elevation;
        let ax = Axes::world();
        let mut holes: Vec<(P2, P2)> = Vec::new();
        if s > 0 {
            holes.extend(b.storeys[s - 1].stairs.iter().map(|h| bounds(&h.hole)));
            holes.extend(st.rooms.iter().filter(|r| r.kind == RoomKind::Lift).map(|r| {
                let (lo, hi) = r.bounds();
                ([lo[0] + 0.1, lo[1] + 0.1], [hi[0] - 0.1, hi[1] - 0.1])
            }));
        }
        let timber = b.construction == Construction::TimberFrame;
        // finish, room by room
        for r in &st.rooms {
            let (m, t) = match r.finishes.floor {
                FloorFinish::Oak => (Material::Oak, FINISH),
                FloorFinish::Carpet => (Material::Carpet, FINISH),
                FloorFinish::Tile => (Material::Tile, FINISH),
                FloorFinish::Vinyl => (Material::Vinyl, FINISH),
                FloorFinish::Bare => (Material::Concrete, FINISH),
            };
            let (lo, hi) = r.bounds();
            let inset = 0.075;
            let owner = Owner { room: r.id, ..own };
            if slanted(&r.outline).is_some() {
                let k = kind(PartKind::FloorFinish, m);
                self.flat(k, &r.outline, -inset, [z - FINISH, z - FINISH + t], [100.0, 100.0], self.detail.sheet * 1.5, &holes, owner);
                continue;
            }
            self.sheets(
                &ax,
                kind(PartKind::FloorFinish, m),
                true,
                [lo[0] + inset, lo[1] + inset, z - FINISH],
                [hi[0] - inset, hi[1] - inset, z - FINISH + t],
                [100.0, 100.0],
                self.detail.sheet * 1.5,
                &holes,
                &|p| r.contains(p).then_some((owner, BARE)),
            );
        }
        let deck_top = z - FINISH;
        // the ground slab is cast on the soil
        let deck_bottom = if s == 0 && !timber { -0.2 } else { deck_top - f.deck_thickness };
        for outline in &st.outlines {
            let (lo, hi) = bounds(outline);
            // reach the outside of the frame
            let e = if timber { 0.07 } else { 0.10 };
            let grow = |p: P2| inside(outline, [p[0].clamp(lo[0] + 1e-3, hi[0] - 1e-3), p[1].clamp(lo[1] + 1e-3, hi[1] - 1e-3)]);
            let k = kind(if timber { PartKind::Deck } else { PartKind::Slab }, f.deck);
            let seg = if timber { self.detail.sheet } else { self.detail.heavy };
            if timber && outline.len() > 4 {
                self.flat(k, outline, e, [deck_bottom, deck_top], [2.44, 1.22], seg, &holes, own);
                self.joists(b, s, outline, deck_bottom, f, &holes);
                continue;
            }
            self.sheets(
                &ax,
                k,
                true,
                [lo[0] - e, lo[1] - e, deck_bottom],
                [hi[0] + e, hi[1] + e, deck_top],
                if timber { [2.44, 1.22] } else { [100.0, 100.0] },
                seg,
                &holes,
                &|p| grow(p).then_some((own, BARE)),
            );
            if timber {
                self.joists(b, s, outline, deck_bottom, f, &holes);
            }
        }
        if s == 0 && timber {
            // foundation wall under the outside walls and the bearing lines
            for w in st.walls.iter().filter(|w| w.load_bearing) {
                let ax = Axes::wall(w, 0.0);
                self.stick(
                    &ax,
                    kind(PartKind::Foundation, Material::Concrete),
                    0,
                    [-0.1 * f64::from(u8::from(w.is_exterior())), -0.1, -0.5],
                    [w.length() + 0.1 * f64::from(u8::from(w.is_exterior())), 0.1, deck_bottom - f.joist_depth],
                    Owner { wall: w.id, ..own },
                );
            }
        }
    }

    /// Joists along Y between bearing walls, rim boards and headers around stair holes.
    fn joists(&mut self, b: &Building, s: usize, outline: &[P2], top: f64, f: &FloorAssembly, holes: &[(P2, P2)]) {
        let own = Owner { storey: s as u16, ..Default::default() };
        let bottom = top - f.joist_depth;
        let (lo, hi) = bounds(outline);
        let ax = Axes::world();
        let under = if s == 0 { &b.storeys[0].walls } else { &b.storeys[s - 1].walls };
        let half = f.joist_width / 2.0;
        if between_party_walls(b) {
            self.party_joists(outline, bottom, top, holes, own);
            return;
        }
        if outline.len() > 4 {
            self.odd_joists(under, outline, bottom, top, f, holes, own);
            return;
        }
        // rim along the walls that run in X
        for y in [lo[1] - 0.07 + half, hi[1] + 0.07 - half] {
            self.stick(&ax, kind(PartKind::Joist, f.joist), 0, [lo[0] - 0.07, y - half, bottom], [hi[0] + 0.07, y + half, top], own);
        }
        let (y0, y1) = (lo[1] - 0.07 + 2.0 * half, hi[1] + 0.07 - 2.0 * half);
        let n = ((hi[0] - lo[0] + 0.14 - f.joist_width) / f.joist_spacing).ceil() as usize;
        let mut xs: Vec<f64> = (0..=n)
            .map(|i| lo[0] - 0.07 + half + (hi[0] - lo[0] + 0.14 - f.joist_width) * i as f64 / n as f64)
            .collect();
        for h in holes {
            // doubled trimmers beside the hole
            for x in [h.0[0] - half, h.1[0] + half] {
                xs.retain(|o| (o - x).abs() > f.joist_width * 1.02);
                xs.push(x);
            }
        }
        for x in xs {
            let mut bearing: Vec<f64> = under
                .iter()
                .filter(|w| (w.a[1] - w.b[1]).abs() < 1e-6 && x > w.a[0].min(w.b[0]) - 0.1 && x < w.a[0].max(w.b[0]) + 0.1)
                .map(|w| w.a[1])
                .filter(|&y| y > y0 + 0.3 && y < y1 - 0.3)
                .collect();
            bearing.sort_by(f64::total_cmp);
            bearing.dedup_by(|a, b| (*a - *b).abs() < 0.05);
            let mut spans: Vec<(f64, f64)> = Vec::new();
            let mut a = y0;
            for y in bearing.into_iter().chain([y1]) {
                spans.push((a, y));
                a = y;
            }
            for (a, z) in spans {
                // long spans get steel
                let k = kind(PartKind::Joist, if z - a > 5.8 { Material::Steel } else { f.joist });
                let k = if z - a > 5.8 { Kind { shape: Shape::IBeam, ..k } } else { k };
                let cut = holes.iter().find(|h| x > h.0[0] && x < h.1[0] && h.0[1] < z && h.1[1] > a);
                let mut runs = vec![(a, z)];
                if let Some(h) = cut {
                    runs = vec![(a, h.0[1] - 2.0 * f.joist_width), (h.1[1] + 2.0 * f.joist_width, z)];
                }
                for (a, z) in runs {
                    if z - a > 0.05 {
                        self.stick(&ax, k, 1, [x - half, a, bottom], [x + half, z, top], own);
                    }
                }
            }
        }
        for h in holes {
            for (a, z) in [(h.0[1] - 2.0 * f.joist_width, h.0[1]), (h.1[1], h.1[1] + 2.0 * f.joist_width)] {
                if a > y0 && z < y1 {
                    self.stick(&ax, kind(PartKind::Header, f.joist), 0, [h.0[0], a, bottom], [h.1[0], z, top], own);
                }
            }
        }
        // batts between ground floor joists would be hidden: only upper floors get none
    }

    /// Joists under an outline with wings, bays or a tower: a rim along every side, joists from
    /// rim to rim that rest on the walls between.
    #[allow(clippy::too_many_arguments)]
    fn odd_joists(&mut self, under: &[Wall], outline: &[P2], bottom: f64, top: f64, f: &FloorAssembly, holes: &[(P2, P2)], own: Owner) {
        let (half, n) = (f.joist_width / 2.0, outline.len());
        for i in 0..n {
            let (a, b) = (outline[i], outline[(i + 1) % n]);
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            let yaw = (b[1] - a[1]).atan2(b[0] - a[0]);
            let ax = Axes { origin: [a[0], a[1], 0.0], rotation: Quat::from_rotation_z(yaw as f32) };
            self.stick(&ax, kind(PartKind::Joist, f.joist), 0, [0.0, -0.07, bottom], [len, -0.07 + 2.0 * half, top], own);
        }
        let ax = Axes::world();
        let (lo, hi) = bounds(outline);
        let count = ((hi[0] - lo[0]) / f.joist_spacing).ceil() as usize;
        let mut xs: Vec<f64> = (0..count).map(|i| lo[0] + (hi[0] - lo[0]) * (i as f64 + 0.5) / count as f64).collect();
        for h in holes {
            for x in [h.0[0] - half, h.1[0] + half] {
                xs.retain(|o| (o - x).abs() > f.joist_width * 1.02);
                xs.push(x);
            }
        }
        for x in xs {
            for (from, to) in pitched::chords(outline, 0, x + 1.7e-5) {
                let (from, to) = (from + 0.03, to - 0.03);
                let mut cuts = vec![from, to];
                cuts.extend(
                    under
                        .iter()
                        .filter(|w| (w.a[1] - w.b[1]).abs() < 1e-6 && x > w.a[0].min(w.b[0]) - 0.1 && x < w.a[0].max(w.b[0]) + 0.1)
                        .map(|w| w.a[1])
                        .filter(|&y| y > from + 0.3 && y < to - 0.3),
                );
                cuts.sort_by(f64::total_cmp);
                cuts.dedup_by(|a, b| (*a - *b).abs() < 0.05);
                for c in cuts.windows(2) {
                    let cut = holes.iter().find(|h| x > h.0[0] && x < h.1[0] && h.0[1] < c[1] && h.1[1] > c[0]);
                    let runs = match cut {
                        Some(h) => vec![(c[0], h.0[1] - 2.0 * f.joist_width), (h.1[1] + 2.0 * f.joist_width, c[1])],
                        None => vec![(c[0], c[1])],
                    };
                    for (a, z) in runs {
                        if z - a > 0.05 {
                            self.stick(&ax, kind(PartKind::Joist, f.joist), 1, [x - half, a, bottom], [x + half, z, top], own);
                        }
                    }
                }
            }
        }
        for h in holes {
            for (a, z) in [(h.0[1] - 2.0 * f.joist_width, h.0[1]), (h.1[1], h.1[1] + 2.0 * f.joist_width)] {
                self.stick(&ax, kind(PartKind::Header, f.joist), 0, [h.0[0], a, bottom], [h.1[0], z, top], own);
            }
        }
    }

    /// Heavy joists that span a narrow building from one brick side wall to the other, with their
    /// ends in pockets of the brickwork.
    fn party_joists(
        &mut self,
        outline: &[P2],
        bottom: f64,
        top: f64,
        holes: &[(P2, P2)],
        own: Owner,
    ) {
        let (lo, hi) = bounds(outline);
        let (half, pocket) = (0.032, 0.06);
        let ax = Axes::world();
        let k = kind(PartKind::Joist, Material::Timber);
        let count = ((hi[1] - lo[1] - 0.30) / 0.406).ceil().max(1.0);
        let mut ys: Vec<f64> = (0..=count as usize)
            .map(|i| lo[1] + 0.15 + (hi[1] - lo[1] - 0.30) * i as f64 / count)
            .collect();
        for h in holes {
            for y in [h.0[1] - half, h.1[1] + half] {
                ys.retain(|o| (o - y).abs() > 2.04 * half);
                ys.push(y);
            }
        }
        for y in ys {
            for (from, to) in pitched::chords(outline, 1, y + 1.7e-5) {
                let end = |x: f64, s: f64| {
                    if (x - lo[0]).abs() < 1e-6 || (x - hi[0]).abs() < 1e-6 {
                        x - s * pocket
                    } else {
                        x
                    }
                };
                let (from, to) = (end(from, 1.0), end(to, -1.0));
                let cut = holes
                    .iter()
                    .find(|h| y > h.0[1] && y < h.1[1] && h.0[0] < to && h.1[0] > from);
                let runs = match cut {
                    Some(h) => vec![(from, h.0[0] - 2.0 * half), (h.1[0] + 2.0 * half, to)],
                    None => vec![(from, to)],
                };
                for (a, z) in runs {
                    if z - a > 0.05 {
                        self.stick(&ax, k, 0, [a, y - half, bottom], [z, y + half, top], own);
                    }
                }
            }
        }
        for h in holes {
            for (a, z) in [(h.0[0] - 2.0 * half, h.0[0]), (h.1[0], h.1[0] + 2.0 * half)] {
                if a > lo[0] + 0.1 && z < hi[0] - 0.1 {
                    self.stick(
                        &ax,
                        kind(PartKind::Header, Material::Timber),
                        1,
                        [a, h.0[1], bottom],
                        [z, h.1[1], top],
                        own,
                    );
                }
            }
        }
    }

    /// Steel under every stretch of an outside wall that has no wall below it, such as the brick
    /// front over a shop's set-back door.
    fn lintels(&mut self, b: &Building, s: usize, f: &FloorAssembly) {
        let Some(below) = s.checked_sub(1).map(|k| &b.storeys[k].walls) else {
            return;
        };
        let st = &b.storeys[s];
        for w in st
            .walls
            .iter()
            .filter(|w| w.is_exterior() && w.assembly == WallAssembly::OldBrick)
        {
            let held = |u: f64| {
                let p = w.at(u, 0.0);
                below.iter().any(|o| {
                    let l = o.length().max(1e-9);
                    let d = [(o.b[0] - o.a[0]) / l, (o.b[1] - o.a[1]) / l];
                    let v = [p[0] - o.a[0], p[1] - o.a[1]];
                    let along = v[0] * d[0] + v[1] * d[1];
                    (v[0] * d[1] - v[1] * d[0]).abs() < 0.05 && along > -0.01 && along < l + 0.01
                })
            };
            let n = (w.length() / 0.05).ceil() as usize;
            let at = |i: usize| w.length() * i as f64 / n as f64;
            let mut from = None;
            for i in 0..=n {
                let free = i < n && !held((at(i) + at(i + 1)) / 2.0);
                match (from, free) {
                    (None, true) => from = Some(at(i)),
                    (Some(a), false) => {
                        let (a, z) = ((a - 0.30).max(0.0), (at(i) + 0.30).min(w.length()));
                        let top = -FINISH - f.deck_thickness;
                        let k = Kind {
                            shape: Shape::IBeam,
                            ..kind(PartKind::Beam, Material::Steel)
                        };
                        self.stick(
                            &Axes::wall(w, st.elevation),
                            k,
                            0,
                            [a, -0.09, top - f.joist_depth],
                            [z, 0.09, top],
                            Owner {
                                storey: s as u16,
                                wall: w.id,
                                ..Default::default()
                            },
                        );
                        from = None;
                    }
                    _ => {}
                }
            }
        }
    }

    /// Steel or concrete frame of one storey: columns, beams.
    fn skeleton(&mut self, b: &Building, s: usize, f: &FloorAssembly) {
        let st = &b.storeys[s];
        let own = Owner { storey: s as u16, ..Default::default() };
        let steel = b.construction == Construction::SteelFrame;
        let ax = Axes::world();
        let (z0, z1) = (st.elevation - FINISH, st.elevation + st.height - FINISH - f.deck_thickness);
        for outline in &st.outlines {
            let (lo, hi) = bounds(outline);
            let c = if steel { 0.15 } else { 0.20 };
            let inset = if steel { 0.40 } else { 0.10 };
            let mut ys = vec![lo[1] + inset, hi[1] - inset];
            // hall lines carry the inner columns
            for r in st.rooms.iter().filter(|r| r.kind == RoomKind::Hall) {
                let (a, z) = r.bounds();
                ys.extend([a[1], z[1]]);
            }
            ys.sort_by(f64::total_cmp);
            ys.dedup_by(|a, b| (*a - *b).abs() < 1.2);
            let bays = ((hi[0] - lo[0]) / 6.5).round().max(1.0) as usize;
            let xs: Vec<f64> = (0..=bays)
                .map(|i| lo[0] + inset + (hi[0] - lo[0] - 2.0 * inset) * i as f64 / bays as f64)
                .collect();
            let lift = |p: P2| {
                st.rooms.iter().any(|r| {
                    matches!(r.kind, RoomKind::Lift | RoomKind::StairHall) && {
                        let (a, z) = r.bounds();
                        p[0] > a[0] - c && p[0] < z[0] + c && p[1] > a[1] - c && p[1] < z[1] + c
                    }
                })
            };
            let m = if steel { Material::Steel } else { Material::Concrete };
            let bh = if steel { f.joist_depth } else { 0.45 };
            let bw = if steel { 0.10 } else { 0.15 };
            let beam = Kind { shape: if steel { Shape::IBeam } else { Shape::Box }, ..kind(PartKind::Beam, m) };
            for &y in &ys {
                for &x in &xs {
                    if !lift([x, y]) {
                        self.stick(&ax, Kind { paint: if steel { [0.78, 0.77, 0.74] } else { BARE }, ..kind(PartKind::Column, m) }, 2, [x - c, y - c, z0], [x + c, y + c, z1], own);
                    }
                }
                for p in xs.windows(2) {
                    self.stick(&ax, beam, 0, [p[0] + c, y - bw, z1 - bh], [p[1] - c, y + bw, z1], own);
                }
            }
            for &x in &xs {
                for p in ys.windows(2) {
                    let q = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
                    let a = Axes { origin: [x, p[0] + c, 0.0], rotation: q };
                    self.stick(&a, beam, 0, [0.0, -bw, z1 - bh], [p[1] - p[0] - 2.0 * c, bw, z1], own);
                }
            }
            if steel {
                // secondary beams halve each bay
                for p in xs.windows(2) {
                    let x = (p[0] + p[1]) / 2.0;
                    for q in ys.windows(2) {
                        let r = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
                        let a = Axes { origin: [x, q[0] + bw, 0.0], rotation: r };
                        self.stick(&a, beam, 0, [0.0, -0.075, z1 - 0.26], [q[1] - q[0] - 2.0 * bw, 0.075, z1], own);
                    }
                }
            }
        }
    }

    fn wall(&mut self, b: &Building, s: usize, w: &Wall, top: f64, floor: &FloorAssembly) {
        let st = &b.storeys[s];
        let own = Owner { storey: s as u16, wall: w.id, ..Default::default() };
        let len = w.length();
        if len < 0.05 {
            return;
        }
        let bottom = -FINISH;
        let ax = Axes::wall(w, st.elevation);
        let total = w.assembly.thickness();
        let paint = |side: usize| {
            st.rooms.iter().find(|r| r.id == w.sides[side]).map_or(BARE, |r| r.finishes.wall)
        };
        let holes: Vec<(P2, P2)> = w
            .openings
            .iter()
            .map(|o| ([o.along - o.width / 2.0, o.sill - if o.sill == 0.0 { 0.05 } else { 0.0 }], [o.along + o.width / 2.0, o.sill + o.height]))
            .collect();
        // partitions in tall buildings stop above the hanging ceiling
        let framed = matches!(w.assembly, WallAssembly::MetalStud | WallAssembly::GlassPartition);
        let top = if framed && b.construction == Construction::SteelFrame { st.height - floor.depth + 0.06 } else { top };
        let mut o = total / 2.0;
        for (li, l) in w.assembly.layers().iter().enumerate() {
            let (o1, o0) = (o, o - l.thickness);
            o = o0;
            let mid = (o0 + o1) / 2.0;
            let (e0, e1) = (end(st, w, w.a, true, mid), end(st, w, w.b, false, mid));
            let (u0, u1) = (e0, len - e1);
            let outer = w.is_exterior();
            // the skin covers the floor edge down to the foundation
            let skirt = if s == 0 && b.construction == Construction::TimberFrame {
                bottom - floor.deck_thickness - floor.joist_depth
            } else {
                bottom
            };
            match l.role {
                LayerRole::Solid => {
                    let concrete = w.assembly == WallAssembly::ConcreteCore;
                    let k = kind(if concrete { PartKind::CoreWall } else { PartKind::Masonry }, l.material);
                    let full = st.height - FINISH;
                    let (z1, z1_owner) = if l.material == Material::Brick { (full, own) } else { (top, own) };
                    let (bs, seg) = if concrete { ([50.0, 50.0], self.detail.heavy) } else { ([1.125, 0.6], 0.6) };
                    self.sheets(&ax, k, false, [u0, o0, bottom], [u1, o1, z1], bs, seg, &holes, &|_| Some((z1_owner, BARE)));
                }
                LayerRole::Sheet => match l.material {
                    Material::Drywall => {
                        let side = usize::from(li > 0);
                        let k = kind(PartKind::Drywall, Material::Drywall);
                        let mut p = own;
                        p.room = w.sides[side];
                        let tint = paint(side);
                        self.sheets(&ax, k, false, [u0, o0, 0.0], [u1, o1, top], [2.44, 1.22], self.detail.sheet, &holes, &|_| Some((p, tint)));
                    }
                    Material::Siding => self.siding(&ax, [u0, u1], [o0, o1], skirt, st.height - FINISH, &holes, own, siding_paint(b.seed)),
                    m => {
                        let k = kind(
                            match m {
                                Material::Housewrap => PartKind::Wrap,
                                Material::Insulation => PartKind::Insulation,
                                _ => PartKind::Sheathing,
                            },
                            m,
                        );
                        // sheathing ties the storeys together
                        let z1 = if m == Material::Insulation { top } else { st.height - FINISH };
                        self.sheets(&ax, k, false, [u0, o0, if m == Material::Insulation { bottom } else { skirt }], [u1, o1, z1], [2.44, 1.22], self.detail.sheet * 1.4, &holes, &|_| Some((own, BARE)));
                    }
                },
                LayerRole::Frame { spacing_mm, insulated } => {
                    let pitch = f64::from(spacing_mm) / 1000.0;
                    if l.material == Material::Aluminium {
                        self.glazing(&ax, w, [u0, u1], [o0, o1], bottom, if outer { st.height - FINISH } else { top }, pitch, floor, st.height, own);
                    } else {
                        self.studs(&ax, w, [u0, u1], [o0, o1], bottom, top, l.material, pitch, insulated, own);
                    }
                }
            }
        }
        for op in &w.openings {
            self.fill_opening(&ax, w, op, total, own);
        }
        if !w.is_exterior() || b.construction == Construction::TimberFrame {
            self.baseboard(&ax, st, w, total, own, &holes);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn siding(&mut self, ax: &Axes, u: [f64; 2], o: [f64; 2], z0: f64, z1: f64, holes: &[(P2, P2)], own: Owner, paint: [f32; 3]) {
        let rows = ((z1 - z0) / 0.18).round().max(1.0) as usize;
        let h = (z1 - z0) / rows as f64;
        let k = Kind { paint, ..kind(PartKind::Siding, Material::Siding) };
        for r in 0..rows {
            let (a, b) = (z0 + r as f64 * h, z0 + (r + 1) as f64 * h);
            // openings cut whole rows: close enough behind the casing
            let mid = (a + b) / 2.0;
            let mut runs = vec![(u[0], u[1])];
            for hole in holes.iter().filter(|x| mid > x.0[1] - 0.02 && mid < x.1[1] + 0.02) {
                runs = runs
                    .into_iter()
                    .flat_map(|(p, q)| [(p, q.min(hole.0[0])), (p.max(hole.1[0]), q)])
                    .filter(|(p, q)| q - p > 0.01)
                    .collect();
            }
            for (p, q) in runs {
                let first = 1.2 + 1.2 * (r % 3) as f64;
                let mut from = p;
                while from < q - 1e-6 {
                    let to = (from + if from == p { first } else { 3.6 }).min(q);
                    let seed = self.new_board();
                    for s in segments(from, to, 10.0, self.detail.stick * 1.4, &[]) {
                        self.piece(ax, k, [s.a, o[0] - 0.003, a], [s.b, o[1], b], [from, o[0] - 0.003, a], [to, o[1], b], seed, own);
                    }
                    from = to;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn studs(&mut self, ax: &Axes, w: &Wall, u: [f64; 2], o: [f64; 2], z0: f64, z1: f64, m: Material, pitch: f64, insulated: bool, own: Owner) {
        let metal = m == Material::MetalStud;
        let t = if metal { 0.032 } else { 0.038 };
        let (stud, plate) = (kind(PartKind::Stud, m), kind(PartKind::Plate, m));
        let door = |p: f64, q: f64| w.openings.iter().any(|x| x.sill < 0.01 && q > x.along - x.width / 2.0 + 1e-4 && p < x.along + x.width / 2.0 - 1e-4);
        // bottom plate stops at doors
        let mut cuts: Vec<f64> = vec![u[0], u[1]];
        for x in w.openings.iter().filter(|x| x.sill < 0.01) {
            cuts.extend([x.along - x.width / 2.0, x.along + x.width / 2.0]);
        }
        cuts.sort_by(f64::total_cmp);
        for c in cuts.windows(2) {
            if !door(c[0], c[1]) {
                self.stick(ax, plate, 0, [c[0], o[0], z0], [c[1], o[1], z0 + t], own);
            }
        }
        let caps = if metal { 1 } else { 2 };
        for k in 0..caps {
            let z = z1 - t * f64::from(k + 1);
            // stagger the two top plates so their joints do not line up
            let shift = 1.2 * f64::from(k);
            if u[1] - u[0] > 5.0 && shift > 0.0 {
                self.stick(ax, plate, 0, [u[0], o[0], z], [u[0] + shift, o[1], z + t], own);
                self.stick(ax, plate, 0, [u[0] + shift, o[0], z], [u[1], o[1], z + t], own);
            } else {
                self.stick(ax, plate, 0, [u[0], o[0], z], [u[1], o[1], z + t], own);
            }
        }
        let (lo, hi) = (z0 + t, z1 - t * f64::from(caps));
        let mut full: Vec<f64> = vec![u[0], u[1] - t];
        let n = ((u[1] - u[0]) / pitch).floor() as usize;
        full.extend((1..=n).map(|i| u[0] + i as f64 * pitch).filter(|x| x + t < u[1] - t - 0.02));
        // king studs beside openings; common studs stay out of the openings and off the kings
        let mut kings = Vec::new();
        for x in &w.openings {
            kings.extend([x.along - x.width / 2.0 - 2.0 * t, x.along + x.width / 2.0 + t]);
        }
        full.retain(|p| {
            !w.openings.iter().any(|x| p + t > x.along - x.width / 2.0 - 2.0 * t - 0.01 && *p < x.along + x.width / 2.0 + 2.0 * t + 0.01)
        });
        let common = full.clone();
        full.extend(kings.iter().copied().filter(|k| *k >= u[0] - 1e-6 && k + t <= u[1] + 1e-6));
        full.sort_by(f64::total_cmp);
        full.dedup_by(|a, b| (*a - *b).abs() < t);
        for &p in &full {
            self.stick(ax, stud, 2, [p, o[0], lo], [p + t, o[1], hi], own);
        }
        for x in &w.openings {
            let (a, b) = (x.along - x.width / 2.0, x.along + x.width / 2.0);
            let head = x.sill + x.height;
            let hh: f64 = if metal { 0.04 } else if x.width > 1.6 { 0.235 } else { 0.185 };
            let hh = hh.min(hi - head);
            if hh < 0.02 {
                continue;
            }
            // jack studs carry the header
            for j in [a - t, b] {
                if j >= u[0] - 1e-6 && j + t <= u[1] + 1e-6 {
                    self.stick(ax, stud, 2, [j, o[0], lo], [j + t, o[1], head], own);
                }
            }
            self.stick(ax, kind(PartKind::Header, m), 0, [a - t, o[0], head], [b + t, o[1], head + hh], own);
            let cripples = ((b - a) / pitch).ceil().max(1.0) as usize;
            for c in 0..=cripples {
                let p = a + (b - a - t) * c as f64 / cripples as f64;
                if hi - head - hh > 0.03 {
                    self.block(ax, stud, [p, o[0], head + hh], [p + t, o[1], hi], own);
                }
                if x.sill > 0.2 {
                    self.block(ax, stud, [p, o[0], lo], [p + t, o[1], x.sill - t], own);
                }
            }
            if x.sill > 0.2 {
                self.block(ax, plate, [a, o[0], x.sill - t], [b, o[1], x.sill], own);
            }
        }
        // what runs between the studs
        let bays: Vec<(f64, f64)> = common.iter().copied().chain(kings.iter().copied()).collect::<Vec<_>>().sorted_pairs(t);
        for (i, &(p, q)) in bays.iter().enumerate() {
            let clear = !w.openings.iter().any(|x| q > x.along - x.width / 2.0 - 0.02 && p < x.along + x.width / 2.0 + 0.02);
            if insulated && clear && q - p > 0.06 {
                let seed = self.new_board();
                let (a, b) = (lo, hi);
                for s in segments(a, b, 10.0, self.detail.stick * 1.4, &[]) {
                    self.piece(ax, kind(PartKind::Insulation, Material::Insulation), [p, o[0] + 0.012, s.a], [q, o[1], s.b], [p, o[0] + 0.012, a], [q, o[1], b], seed, own);
                }
            }
            // a cable at outlet height through every bay, up beside every fifth stud
            let face = if insulated { [o[0] + 0.002, o[0] + 0.012] } else { [(o[0] + o[1]) / 2.0 - 0.005, (o[0] + o[1]) / 2.0 + 0.005] };
            if clear && q - p > 0.05 {
                let k = Kind { paint: [0.85, 0.72, 0.2], ..kind(PartKind::Wire, Material::Copper) };
                self.block(ax, k, [p, face[0], 0.60], [q, face[1], 0.612], own);
                if i % 5 == 2 && q - p > 0.1 {
                    self.block(ax, k, [p + 0.001, face[0], 0.613], [p + 0.013, face[1], hi], own);
                }
            }
        }
    }

    /// Mullions and panes of a curtain wall or glass partition.
    #[allow(clippy::too_many_arguments)]
    fn glazing(&mut self, ax: &Axes, w: &Wall, u: [f64; 2], o: [f64; 2], z0: f64, z1: f64, pitch: f64, floor: &FloorAssembly, height: f64, own: Owner) {
        let t = 0.05;
        let k = Kind { paint: [0.09, 0.09, 0.10], ..kind(PartKind::Mullion, Material::Aluminium) };
        let glass = kind(PartKind::Glass, Material::Glass);
        let n = ((u[1] - u[0]) / pitch).round().max(1.0) as usize;
        let mut xs: Vec<f64> = (0..=n).map(|i| u[0] + t / 2.0 + (u[1] - u[0] - t) * i as f64 / n as f64).collect();
        for x in &w.openings {
            let (a, b) = (x.along - x.width / 2.0 - t / 2.0, x.along + x.width / 2.0 + t / 2.0);
            xs.retain(|p| *p < a - 0.25 || *p > b + 0.25 || (*p - u[0]).abs() < t || (*p - u[1]).abs() < t);
            xs.extend([a, b]);
        }
        xs.sort_by(f64::total_cmp);
        for &x in &xs {
            self.stick(ax, k, 2, [x - t / 2.0, o[0], z0], [x + t / 2.0, o[1], z1], own);
        }
        let mid = (o[0] + o[1]) / 2.0;
        // rails: floor, sill of the spandrel over the ceiling, top
        let spandrel = height - floor.depth;
        let mut rails = vec![z0, z1 - t];
        if w.is_exterior() {
            rails.push(spandrel);
            rails.push(0.9);
        }
        rails.sort_by(f64::total_cmp);
        for p in xs.windows(2) {
            let (a, b) = (p[0] + t / 2.0, p[1] - t / 2.0);
            if b - a < 0.03 {
                continue;
            }
            let door = w.openings.iter().find(|x| (a + b) / 2.0 > x.along - x.width / 2.0 && (a + b) / 2.0 < x.along + x.width / 2.0);
            let mut zs = rails.clone();
            if let Some(d) = door {
                zs.retain(|z| *z > d.height + 0.1);
                zs.push(d.sill + d.height);
                zs.sort_by(f64::total_cmp);
            }
            for &z in &zs {
                self.block(ax, k, [a, o[0], z], [b, o[1], z + t], own);
            }
            for r in zs.windows(2) {
                let (za, zb) = (r[0] + t, r[1]);
                let opaque = w.is_exterior() && za > spandrel - 0.01;
                if opaque {
                    let panel = Kind { paint: [0.16, 0.18, 0.20], ..kind(PartKind::Glass, Material::Glass) };
                    self.block(ax, panel, [a, mid - 0.008, za], [b, mid + 0.008, zb], own);
                } else {
                    // a pane is four pieces of one sheet, so it can crack before it falls
                    let seed = self.new_board();
                    let (lo, hi) = ([a, mid - 0.006, za], [b, mid + 0.006, zb]);
                    let cut = if zb - za > 0.8 { 2 } else { 1 };
                    let xc = a + (b - a) * (0.35 + 0.3 * (seed & 255) as f64 / 255.0);
                    let zc = za + (zb - za) * (0.35 + 0.3 * (seed >> 8 & 255) as f64 / 255.0);
                    for i in 0..cut {
                        for j in 0..cut {
                            let us = if cut == 1 { (a, b) } else if i == 0 { (a, xc) } else { (xc, b) };
                            let ws = if cut == 1 { (za, zb) } else if j == 0 { (za, zc) } else { (zc, zb) };
                            self.piece(ax, glass, [us.0, lo[1], ws.0], [us.1, hi[1], ws.1], lo, hi, seed, own);
                        }
                    }
                }
            }
        }
    }

    fn fill_opening(&mut self, ax: &Axes, w: &Wall, op: &Opening, total: f64, own: Owner) {
        let (a, b) = (op.along - op.width / 2.0, op.along + op.width / 2.0);
        let (z0, z1) = (op.sill, op.sill + op.height);
        let t = 0.03;
        let half = total / 2.0;
        let glazed = matches!(w.assembly, WallAssembly::CurtainWall | WallAssembly::GlassPartition);
        let white = [0.82, 0.81, 0.78];
        let trim = Kind { paint: white, ..kind(PartKind::Trim, Material::Oak) };
        let frame = Kind { paint: if op.style.is_window() { white } else { [0.72, 0.70, 0.66] }, ..kind(PartKind::WindowFrame, Material::Oak) };
        if !glazed && op.style != OpeningStyle::GarageDoor {
            // jamb lining and casing on both faces
            self.block(ax, frame, [a, -half, z0], [a + t, half, z1], own);
            self.block(ax, frame, [b - t, -half, z0], [b, half, z1], own);
            self.block(ax, frame, [a + t, -half, z1 - t], [b - t, half, z1], own);
            for side in [-1.0, 1.0] {
                let (p, q) = (side * half, side * (half + 0.016));
                let (p, q) = (p.min(q), p.max(q));
                self.block(ax, trim, [a - 0.07, p, z0], [a + 0.004, q, z1 + 0.07], own);
                self.block(ax, trim, [b - 0.004, p, z0], [b + 0.07, q, z1 + 0.07], own);
                self.block(ax, trim, [a + 0.004, p, z1 - 0.004], [b - 0.004, q, z1 + 0.07], own);
                if op.style.is_window() {
                    let d = 0.035 * side;
                    self.block(ax, trim, [a - 0.09, p.min(q + d), z0 - 0.03], [b + 0.09, q.max(p + d), z0], own);
                }
            }
        }
        let (a, b, z1) = if glazed { (a + 0.003, b - 0.003, z1 - 0.003) } else { (a + t, b - t, z1 - t) };
        match op.style {
            s if s.is_window() => {
                self.block(ax, frame, [a, -half, z0], [b, half, z0 + t], own);
                let z0 = z0 + t;
                let hung = s == OpeningStyle::DoubleHung;
                let halves = if hung { vec![(z0, (z0 + z1) / 2.0, 0.018), ((z0 + z1) / 2.0, z1, -0.018)] } else { vec![(z0, z1, 0.0)] };
                let sash = Kind { paint: white, ..kind(PartKind::WindowFrame, Material::Oak) };
                for (p, q, off) in halves {
                    let r = 0.04;
                    let o = -half * 0.35 + off;
                    self.block(ax, sash, [a, o - 0.017, p], [a + r, o + 0.017, q], own);
                    self.block(ax, sash, [b - r, o - 0.017, p], [b, o + 0.017, q], own);
                    self.block(ax, sash, [a + r, o - 0.017, p], [b - r, o + 0.017, p + r], own);
                    self.block(ax, sash, [a + r, o - 0.017, q - r], [b - r, o + 0.017, q], own);
                    let seed = self.new_board();
                    let (lo, hi) = ([a + r, o - 0.003, p + r], [b - r, o + 0.003, q - r]);
                    let c = lo[0] + (hi[0] - lo[0]) * (0.3 + 0.4 * (seed & 255) as f64 / 255.0);
                    let g = kind(PartKind::Glass, Material::Glass);
                    self.piece(ax, g, lo, [c, hi[1], hi[2]], lo, hi, seed, own);
                    self.piece(ax, g, [c, lo[1], lo[2]], hi, lo, hi, seed, own);
                }
            }
            OpeningStyle::CasedOpening => {}
            OpeningStyle::GarageDoor => {
                for k in 0..4 {
                    let h = (z1 - z0) / 4.0;
                    let z = z0 + h * f64::from(k);
                    self.block(ax, Kind { paint: white, ..kind(PartKind::DoorLeaf, Material::PaintedMetal) }, [a, -0.02, z], [b, 0.02, z + h], own);
                }
            }
            OpeningStyle::LiftDoor => {
                let k = Kind { paint: [0.55, 0.56, 0.58], ..kind(PartKind::DoorLeaf, Material::Steel) };
                let c = (a + b) / 2.0;
                self.block(ax, k, [a, -0.015, z0], [c, 0.015, z1], own);
                self.block(ax, k, [c, -0.015, z0], [b, 0.015, z1], own);
            }
            _ => {
                let (glass, paint) = match op.style {
                    OpeningStyle::ExteriorDoor if !glazed => (false, [0.28, 0.07, 0.05]),
                    OpeningStyle::ExteriorDoor | OpeningStyle::SlidingGlassDoor => (true, BARE),
                    _ => (glazed, [0.78, 0.76, 0.72]),
                };
                let k = if glass { kind(PartKind::DoorLeaf, Material::Glass) } else { Kind { paint, ..kind(PartKind::DoorLeaf, Material::Laminate) } };
                let leaves = if op.width > 1.2 { 2 } else { 1 };
                for l in 0..leaves {
                    let wl = (b - a) / f64::from(leaves);
                    let p = a + wl * f64::from(l);
                    self.block(ax, k, [p, -0.02, z0 + 0.006], [p + wl, 0.02, z1], own);
                    let knob = Kind { shape: Shape::Ball, paint: [0.62, 0.5, 0.28], ..kind(PartKind::DoorLeaf, Material::Steel) };
                    let hx = if (l == 0) == op.hinge_at_a || leaves == 2 && l == 0 { p + wl - 0.09 } else { p + 0.03 };
                    self.block(ax, knob, [hx, 0.021, 0.97], [hx + 0.055, 0.075, 1.025], own);
                    self.block(ax, knob, [hx, -0.075, 0.97], [hx + 0.055, -0.021, 1.025], own);
                }
            }
        }
    }

    fn baseboard(&mut self, ax: &Axes, st: &Storey, w: &Wall, total: f64, own: Owner, holes: &[(P2, P2)]) {
        for (side, sign) in [(0, 1.0), (1, -1.0)] {
            if !w.sides[side].is_some() || w.assembly == WallAssembly::GlassPartition || w.assembly == WallAssembly::ConcreteCore {
                continue;
            }
            let face = sign * total / 2.0;
            let (e0, e1) = (end(st, w, w.a, true, face), end(st, w, w.b, false, face));
            let mut runs = vec![(e0 + 0.013, w.length() - e1 - 0.013)];
            for h in holes.iter().filter(|h| h.0[1] < 0.05) {
                runs = runs.into_iter().flat_map(|(p, q)| [(p, q.min(h.0[0] - 0.072)), (p.max(h.1[0] + 0.072), q)]).filter(|(p, q)| q - p > 0.03).collect();
            }
            let k = Kind { paint: [0.82, 0.81, 0.78], ..kind(PartKind::Trim, Material::Oak) };
            let (p, q) = (face.min(face + sign * 0.012), face.max(face + sign * 0.012));
            for (a, b) in runs {
                self.stick(ax, k, 0, [a, p, 0.001], [b, q, 0.10], Owner { room: w.sides[side], ..own });
            }
        }
    }

    fn stairs(&mut self, b: &Building, st: &Storey, stair: &Stair, own: Owner) {
        let timber = b.construction == Construction::TimberFrame;
        let m = if timber { Material::Oak } else { Material::Concrete };
        let k = kind(PartKind::Stair, m);
        let ax = Axes::world();
        let mut z = st.elevation;
        let hw = stair.width / 2.0;
        let room = st.rooms.iter().find(|r| stair.flights.first().and_then(|f| f.first()).is_some_and(|p| r.contains(*p)));
        let own = Owner { room: room.map_or(Id::NONE, |r| r.id), ..own };
        for (fi, f) in stair.flights.iter().enumerate() {
            let (Some(&p), Some(&q)) = (f.first(), f.last()) else { continue };
            let len = (q[0] - p[0]).hypot(q[1] - p[1]);
            let n = (len / stair.run).round().max(1.0) as usize;
            let yaw = (q[1] - p[1]).atan2(q[0] - p[0]);
            let a = Axes { origin: [p[0], p[1], 0.0], rotation: Quat::from_rotation_z(yaw as f32) };
            let th = if timber { 0.03 } else { 0.0 };
            for i in 0..n {
                let (x0, x1) = (i as f64 * stair.run, (i + 1) as f64 * stair.run);
                let top = z + stair.rise * (i + 1) as f64;
                if timber {
                    self.block(&a, k, [x0 - 0.02, -hw, top - th], [x1, hw, top], own);
                    let riser = Kind { paint: [0.82, 0.81, 0.78], ..k };
                    self.block(&a, riser, [x0, -hw + 0.04, top - stair.rise], [x0 + 0.015, hw - 0.04, top - th], own);
                    // stringers: a stepped board each side
                    for side in [-hw, hw - 0.04] {
                        self.block(&a, k, [x0 + 0.015, side, (top - 0.32).max(z)], [x1 + 0.015, side + 0.04, top - th], own);
                    }
                } else {
                    self.block(&a, k, [x0, -hw, (top - 0.33).max(z)], [x1, hw, top], own);
                }
            }
            z += stair.rise * n as f64;
            if fi + 1 < stair.flights.len() {
                // landing between this flight and the next, on legs
                let next = stair.flights[fi + 1][0];
                let (lo, hi) = bounds(&[q, next]);
                let dir = [(q[0] - p[0]) / len, (q[1] - p[1]) / len];
                z += stair.rise;
                let deep = stair.width;
                let (x0, x1) = (lo[0] - hw, hi[0] + hw);
                let (y0, y1) = if dir[1] > 0.5 { (q[1], q[1] + deep) } else { (q[1] - deep, q[1]) };
                let t = if timber { 0.2 } else { 0.18 };
                self.block(&ax, Kind { kind: PartKind::Stair, ..k }, [x0, y0, z - t], [x1, y1, z], own);
                for x in [x0, x1 - 0.09] {
                    for y in [y0, y1 - 0.09] {
                        self.stick(&ax, kind(PartKind::Stud, if timber { Material::Timber } else { Material::Steel }), 2, [x, y, st.elevation - FINISH], [x + 0.09, y + 0.09, z - t], own);
                    }
                }
            }
        }
    }

    fn ceilings(&mut self, b: &Building, s: usize, st: &Storey, below: f64, f: &FloorAssembly, top: f64) {
        let ax = Axes::world();
        let z = st.elevation + below;
        let holes: Vec<(P2, P2)> = st.stairs.iter().map(|h| bounds(&h.hole)).collect();
        for r in &st.rooms {
            if matches!(r.kind, RoomKind::Lift) || r.kind == RoomKind::StairHall && s + 1 < b.storeys.len() {
                continue;
            }
            let own = Owner { storey: s as u16, room: r.id, ..Default::default() };
            let (lo, hi) = r.bounds();
            let i = 0.062;
            let hung = f.ceiling == Some(Material::CeilingTile);
            let (m, t, board) = if hung { (Material::CeilingTile, 0.016, [1.2, 1.2]) } else { (Material::Drywall, DRYWALL, [2.44, 1.22]) };
            let mut paint = r.finishes.ceiling;
            if hung {
                paint = BARE;
            }
            if slanted(&r.outline).is_some() {
                self.flat(Kind { paint, ..kind(PartKind::Ceiling, m) }, &r.outline, -i, [z - t, z], board, self.detail.sheet * 1.05, &holes, own);
                continue;
            }
            self.sheets(&ax, Kind { paint, ..kind(PartKind::Ceiling, m) }, true, [lo[0] + i, lo[1] + i, z - t], [hi[0] - i, hi[1] - i, z], board, self.detail.sheet * 1.05, &holes, &|p| {
                r.contains(p).then_some((own, paint))
            });
            if f.ceiling.is_some() && b.construction != Construction::TimberFrame {
                // runners and wires that hang the ceiling from the slab
                let ny = ((hi[1] - lo[1]) / 1.2).round().max(1.0) as usize;
                let nx = ((hi[0] - lo[0]) / 2.4).round().max(1.0) as usize;
                for j in 0..=ny {
                    let y = lo[1] + 0.09 + (hi[1] - lo[1] - 0.18) * j as f64 / ny as f64;
                    if !r.contains([(lo[0] + hi[0]) / 2.0, y]) {
                        continue;
                    }
                    let run = Kind { paint: [0.75, 0.75, 0.74], ..kind(PartKind::Hanger, Material::MetalStud) };
                    self.stick(&ax, run, 0, [lo[0] + i, y - 0.012, z], [hi[0] - i, y + 0.012, z + 0.035], own);
                    for k in 0..nx {
                        let x = lo[0] + (hi[0] - lo[0]) * (k as f64 + 0.5) / nx as f64;
                        let w = kind(PartKind::Hanger, Material::Steel);
                        let up = st.elevation + top;
                        self.block(&ax, w, [x - 0.004, y - 0.004, z + 0.035], [x + 0.004, y + 0.004, up], own);
                    }
                }
            }
        }
    }

    /// Ducts, sprinkler and water pipes above the ceilings; drains up the wet walls.
    fn services(&mut self, b: &Building, st: &Storey, s: usize, below: f64, top: f64) {
        let ax = Axes::world();
        if b.construction == Construction::SteelFrame {
            let z = st.elevation + below + 0.12;
            let roof = st.elevation + top;
            for r in &st.rooms {
                let own = Owner { storey: s as u16, room: r.id, ..Default::default() };
                let (lo, hi) = r.bounds();
                if r.kind == RoomKind::Hall {
                    let y = lo[1] + 0.55;
                    let duct = Kind { paint: [0.62, 0.64, 0.66], ..kind(PartKind::Duct, Material::Duct) };
                    self.stick(&ax, duct, 0, [lo[0] + 0.3, y - 0.24, z], [hi[0] - 0.3, y + 0.24, z + 0.24], own);
                    let pipe = Kind { paint: [0.45, 0.05, 0.03], ..kind(PartKind::Pipe, Material::Steel) };
                    self.stick(&ax, pipe, 0, [lo[0] + 0.3, y + 0.55, z + 0.05], [hi[0] - 0.3, y + 0.60, z + 0.10], own);
                    let n = ((hi[0] - lo[0]) / 2.0) as usize;
                    for i in 0..n {
                        let x = lo[0] + 0.8 + (hi[0] - lo[0] - 1.6) * i as f64 / n.max(2) as f64;
                        for y in [y, y + 0.575] {
                            let h = if y < lo[1] + 0.6 { 0.24 } else { 0.10 };
                            self.block(&ax, kind(PartKind::Hanger, Material::Steel), [x - 0.005, y - 0.005, z + h], [x + 0.005, y + 0.005, roof], own);
                        }
                    }
                }
            }
        }
        for w in &st.walls {
            let wet = w.sides.iter().any(|id| st.rooms.iter().any(|r| r.id == *id && r.kind.is_wet()));
            if !wet || w.is_exterior() || w.length() < 1.4 || matches!(w.assembly, WallAssembly::ConcreteCore | WallAssembly::GlassPartition) {
                continue;
            }
            // clear of studs, doors and the cable
            let own = Owner { storey: s as u16, wall: w.id, ..Default::default() };
            let ax = Axes::wall(w, st.elevation);
            let mut u = 0.25;
            while u < w.length() - 0.3 {
                if !w.openings.iter().any(|o| (o.along - u).abs() < o.width / 2.0 + 0.15) {
                    break;
                }
                u += 0.2;
            }
            if u < w.length() - 0.3 {
                let white = Kind { shape: Shape::Cylinder, paint: [0.78, 0.78, 0.75], ..kind(PartKind::Pipe, Material::Pipe) };
                self.stick(&ax, white, 2, [u, -0.035, 0.03], [u + 0.05, 0.015, top - 0.08], own);
                let copper = Kind { shape: Shape::Cylinder, ..kind(PartKind::Pipe, Material::Copper) };
                self.stick(&ax, copper, 2, [u + 0.07, -0.01, 0.03], [u + 0.085, 0.005, top - 0.08], own);
            }
        }
    }

    fn roof(&mut self, b: &Building, r: &Roof) {
        let s = b.storeys.len().saturating_sub(1);
        let own = Owner { storey: b.storeys.len() as u16, ..Default::default() };
        let (lo, hi) = bounds(&r.outline);
        let ax = Axes::world();
        match r.shape {
            RoofShape::Flat { parapet } if b.construction == Construction::TimberFrame => {
                // joists on the last walls, boards, insulation and felt between brick parapets
                let f = b.construction.floor();
                let mut z = r.base + f.joist_depth;
                self.party_joists(&r.outline, r.base, z, &[], own);
                for l in [Layer {
                    material: f.deck,
                    thickness: f.deck_thickness,
                    role: LayerRole::Sheet,
                }]
                .iter()
                .chain(&FLAT_ROOF)
                {
                    let e = 0.105;
                    let k = kind(
                        if l.material == f.deck {
                            PartKind::Deck
                        } else {
                            PartKind::RoofSheet
                        },
                        l.material,
                    );
                    self.sheets(
                        &ax,
                        k,
                        true,
                        [lo[0] + e, lo[1] + e, z],
                        [hi[0] - e, hi[1] - e, z + l.thickness],
                        [2.4, 1.2],
                        self.detail.sheet * 1.4,
                        &[],
                        &|_| Some((own, BARE)),
                    );
                    z += l.thickness;
                }
                let k = kind(PartKind::Masonry, Material::Brick);
                let (o, i) = (0.0115, 0.101);
                for (p, q) in [
                    ([lo[0] - o, lo[1] - o], [hi[0] + o, lo[1] + i]),
                    ([lo[0] - o, hi[1] - i], [hi[0] + o, hi[1] + o]),
                    ([lo[0] - o, lo[1] + i], [lo[0] + i, hi[1] - i]),
                    ([hi[0] - i, lo[1] + i], [hi[0] + o, hi[1] - i]),
                ] {
                    let axis = usize::from(q[1] - p[1] > q[0] - p[0]);
                    let mut a = r.base - FINISH;
                    let courses = ((z + parapet - a) / 0.55).ceil().max(1.0);
                    let step = (z + parapet - a) / courses;
                    for _ in 0..courses as usize {
                        self.stick(&ax, k, axis, [p[0], p[1], a], [q[0], q[1], a + step], own);
                        a += step;
                    }
                }
            }
            RoofShape::Flat { parapet } => {
                let f = b.construction.floor();
                let (z0, e) = (r.base - FINISH - f.deck_thickness, 0.10);
                self.sheets(&ax, kind(PartKind::Slab, f.deck), true, [lo[0] - e, lo[1] - e, z0], [hi[0] + e, hi[1] + e, r.base - FINISH], [100.0, 100.0], self.detail.heavy, &[], &|_| Some((own, BARE)));
                let mut z = r.base - FINISH;
                for l in FLAT_ROOF {
                    self.sheets(&ax, kind(PartKind::RoofSheet, l.material), true, [lo[0] + 0.1, lo[1] + 0.1, z], [hi[0] - 0.1, hi[1] - 0.1, z + l.thickness], [2.4, 2.4], self.detail.heavy * 1.3, &[], &|_| Some((own, BARE)));
                    z += l.thickness;
                }
                let m = if b.construction == Construction::SteelFrame { Material::PaintedMetal } else { Material::Brick };
                let k = Kind { paint: if m == Material::Brick { BARE } else { [0.16, 0.18, 0.20] }, ..kind(PartKind::Masonry, m) };
                for (p, q) in [([lo[0] - e, lo[1] - e], [hi[0] + e, lo[1] + e]), ([lo[0] - e, hi[1] - e], [hi[0] + e, hi[1] + e]), ([lo[0] - e, lo[1] + e], [lo[0] + e, hi[1] - e]), ([hi[0] - e, lo[1] + e], [hi[0] + e, hi[1] - e])] {
                    let axis = usize::from(q[1] - p[1] > q[0] - p[0]);
                    self.stick(&ax, k, axis, [p[0], p[1], r.base - FINISH], [q[0], q[1], r.base + parapet], own);
                }
                // plant on the roof
                let c = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0 + 1.0];
                let metal = Kind { paint: [0.50, 0.52, 0.53], ..kind(PartKind::Item, Material::PaintedMetal) };
                for i in 0..2 {
                    let x = c[0] - 3.0 + 6.0 * f64::from(i);
                    self.block(&ax, metal, [x - 1.1, c[1] - 0.8, z], [x + 1.1, c[1] + 0.8, z + 1.4], Owner { item: Id::of(&[r.id.0, i as u64]), ..own });
                }
            }
            RoofShape::Gable if !pitched::general(b) => self.gable(b, s, r, own),
            RoofShape::Gable | RoofShape::Hip => self.hipped(b, r, own),
        }
    }

    /// Rafters and plank deck of a roof that meets others: every stick ends where its slope does.
    fn hipped(&mut self, b: &Building, r: &Roof, own: Owner) {
        let shape = pitched::shape(b, r);
        let (rw, rd, deck) = (0.038, 0.184, 0.012);
        let seat = 0.05;
        for f in &shape.faces {
            let turn = Quat::from_rotation_z(f.yaw() as f32) * Quat::from_rotation_x(f.slope as f32);
            // a lift straight up keeps hips and valleys over their lines
            let lean = f.slope.tan();
            let mut ax = Axes { origin: [f.origin[0], f.origin[1], f.origin[2] - seat], rotation: turn };
            let (lo, hi) = f.pieces.iter().flatten().fold(([f64::MAX; 2], [f64::MIN; 2]), |(a, b), p| {
                ([a[0].min(p[0]), a[1].min(p[1])], [b[0].max(p[0]), b[1].max(p[1])])
            });
            if lo[0] > hi[0] {
                continue;
            }
            let n = ((hi[0] - lo[0] - rw) / RAFTER_SPACING).ceil().max(1.0) as usize;
            for i in 0..=n {
                let u = lo[0] + 0.004 + (hi[0] - lo[0] - rw - 0.008) * i as f64 / n as f64;
                let spans = f.pieces.iter().flat_map(|p| {
                    let (a, z) = (pitched::chords(p, 0, u), pitched::chords(p, 0, u + rw));
                    a.first().zip(z.first()).map(|(a, z)| (a.0.max(z.0), a.1.min(z.1)))
                });
                for (a, z) in pitched::merged(spans.filter(|s| s.1 - s.0 > 0.05).collect()) {
                    self.stick(&ax, kind(PartKind::Rafter, Material::Timber), 1, [u, a, 0.0], [u + rw, z, rd], own);
                }
            }
            let o = ax.at([0.0, rd * lean, rd]);
            ax.origin = [f64::from(o.x), f64::from(o.y), f64::from(o.z)];
            let rows = ((hi[1] - lo[1]) / 0.19).ceil() as usize;
            for i in 0..rows {
                let (v0, v1) = (lo[1] + 0.19 * i as f64, (lo[1] + 0.19 * (i + 1) as f64).min(hi[1]));
                if v1 - v0 < 0.02 {
                    continue;
                }
                for (a, z) in f.row(v0, v1) {
                    self.stick(&ax, kind(PartKind::RoofSheet, Material::Osb), 0, [a, v0, 0.0], [z, v1 - 0.003, deck], own);
                }
            }
        }
        for g in &shape.gables {
            let len = (g.b[0] - g.a[0]).hypot(g.b[1] - g.a[1]);
            let yaw = (g.b[1] - g.a[1]).atan2(g.b[0] - g.a[0]);
            let ax = Axes { origin: [g.a[0], g.a[1], g.base], rotation: Quat::from_rotation_z(yaw as f32) };
            let top = g.poly.iter().map(|p| p[1]).fold(0.0, f64::max);
            let rows = (top / 0.18).ceil() as usize;
            for i in 0..rows {
                let (z0, z1) = (0.18 * i as f64, 0.18 * (i + 1) as f64);
                for (a, z) in pitched::chords(&g.poly, 1, z0 + 1e-4).into_iter().zip(pitched::chords(&g.poly, 1, z1)).map(|(a, b)| (a.0.max(b.0), a.1.min(b.1))) {
                    let grow = 0.10 / r.pitch;
                    self.stick(&ax, kind(PartKind::Sheathing, Material::Osb), 0, [(a - grow).max(-0.07), -0.081, z0], [(z + grow).min(len + 0.07), -0.07, z1], own);
                }
            }
            let studs = (len / 0.61).ceil() as usize;
            for i in 1..studs {
                let u = len * i as f64 / studs as f64;
                for (a, z) in pitched::chords(&g.poly, 0, u) {
                    if z - a > 0.25 {
                        self.stick(&ax, kind(PartKind::Stud, Material::Timber), 2, [u - 0.019, -0.07, a], [u + 0.019, 0.019, z - 0.03], own);
                    }
                }
            }
        }
        // joists over the rooms below, level with a floor above if there is one
        let Some(s) = b.storeys.iter().position(|s| (s.elevation + s.height - r.base).abs() < 0.02) else { return };
        let floor = b.construction.floor();
        let (bottom, up) = if s + 1 == b.storeys.len() {
            (r.base, r.base + 0.14)
        } else {
            let top = r.base - FINISH - floor.deck_thickness;
            (top - floor.joist_depth, top)
        };
        let ax = Axes::world();
        {
            let part = &r.outline;
            let (lo, hi) = bounds(part);
            let count = ((hi[0] - lo[0]) / 0.61).ceil().max(2.0) as usize;
            for i in 0..=count {
                let x = lo[0] + 0.03 + (hi[0] - lo[0] - 0.06) * i as f64 / count as f64;
                for (mut a, z) in pitched::chords(part, 0, x) {
                    // not through a storey above, nor twice where another roof lies over this one
                    let busy = |y: f64| {
                        b.storeys[s + 1..].iter().any(|t| t.outlines.iter().any(|o| inside(o, [x, y])))
                            || b.roofs.iter().take_while(|o| o.id != r.id).any(|o| (o.base - r.base).abs() < 0.02 && inside(&o.outline, [x, y]))
                            || !b.storeys[s].outlines.iter().any(|o| inside(o, [x, y]))
                    };
                    a += 0.02;
                    let steps = ((z - 0.02 - a) / 0.05) as usize;
                    let mut from = None;
                    for k in 0..=steps {
                        let y = a + 0.05 * k as f64;
                        let free = !busy(y);
                        if free && from.is_none() {
                            from = Some(y);
                        }
                        if let (Some(f), true) = (from, !free || k == steps) {
                            if y - f > 0.2 {
                                self.stick(&ax, kind(PartKind::Joist, Material::Timber), 1, [x - 0.019, f, bottom], [x + 0.019, y, up], own);
                            }
                            from = None;
                        }
                    }
                }
            }
        }
    }

    /// Rafters, ties, deck, underlay, shingles and boarded gable ends; ridge along the longer side.
    fn gable(&mut self, b: &Building, s: usize, r: &Roof, own: Owner) {
        let (lo, hi) = bounds(&r.outline);
        let along_x = hi[0] - lo[0] >= hi[1] - lo[1];
        let (len, span) = if along_x { (hi[0] - lo[0], hi[1] - lo[1]) } else { (hi[1] - lo[1], hi[0] - lo[0]) };
        let ends = b.roof_ends(r);
        // u along the ridge, v across, from the corner
        let turn = if along_x { Quat::IDENTITY } else { Quat::from_rotation_z(std::f32::consts::FRAC_PI_2) };
        let origin = if along_x { [lo[0], lo[1], r.base] } else { [hi[0], lo[1], r.base] };
        let flat = Axes { origin, rotation: turn };
        let half = span / 2.0 + 0.07;
        let slope = r.pitch.atan();
        let (sn, cs) = slope.sin_cos();
        let rise = half * r.pitch;
        let rafter = kind(PartKind::Rafter, Material::Timber);
        let (rw, rd) = (0.038, 0.184);
        let n = ((len + 0.14 - rw) / RAFTER_SPACING).ceil() as usize;
        let us: Vec<f64> = (0..=n).map(|i| -0.07 + (len + 0.14 - rw) * i as f64 / n as f64).collect();
        // no rafter inside the wall this roof leans on
        let us: Vec<f64> = us.into_iter().filter(|u| (*u > 0.0 || ends[0] > 0.0) && (u + rw < len || ends[1] > 0.0)).collect();
        // ridge board, its top level with the rafters'
        let depth_v = rd / cs;
        let seat = 0.05;
        let ridge_top = rise + depth_v - seat - 0.03;
        self.stick(&flat, kind(PartKind::Beam, Material::Timber), 0, [-ends[0], half - 0.07 - 0.019, ridge_top - 0.30], [len + ends[1], half - 0.07 + 0.019, ridge_top], own);
        // two slopes: local u along the ridge, v up the slope, w out of the roof
        for side in 0..2 {
            let up = if side == 0 { 1.0 } else { -1.0 };
            let v0 = if side == 0 { -0.07 } else { span + 0.07 };
            let tilt = turn * Quat::from_rotation_x((up * slope) as f32);
            let o = flat.at([0.0, v0, -seat]);
            let ax = Axes { origin: [f64::from(o.x), f64::from(o.y), f64::from(o.z)], rotation: tilt };
            let top = (half - 0.019) / cs - rd * sn / cs * 0.0;
            let y = |a: f64, b: f64| if side == 0 { (a, b) } else { (-b, -a) };
            for &u in &us {
                let (y0, y1) = y(-r.eaves / cs, top - 0.002);
                self.stick(&ax, rafter, 1, [u, y0, 0.0], [u + rw, y1, rd], own);
            }
            let mut w = rd;
            for l in PITCHED_ROOF {
                let (y0, y1) = y(-r.eaves / cs - 0.02, top + (w + 0.006) * 0.0);
                let k = kind(PartKind::RoofSheet, l.material);
                let (board, seg) = if l.material == Material::Shingle { ([1.0, 0.5], 0.5_f64.max(self.detail.sheet)) } else { ([2.44, 1.22], self.detail.sheet * 1.3) };
                self.sheets(&ax, k, true, [-ends[0], y0, w], [len + ends[1], y1, w + l.thickness], board, seg, &[], &|_| Some((own, BARE)));
                w += l.thickness;
            }
            // ridge caps
            let (y0, y1) = y(top - 0.15, top + 0.014);
            self.stick(&ax, kind(PartKind::RoofSheet, Material::Shingle), 0, [-ends[0], y0, w], [len + ends[1], y1, w + 0.007], own);
            // fascia along the eaves
            let (y0, y1) = y(-r.eaves / cs - 0.022, -r.eaves / cs - 0.002);
            self.stick(&ax, Kind { paint: [0.82, 0.81, 0.78], ..kind(PartKind::Trim, Material::Oak) }, 0, [-ends[0], y0, 0.02], [len + ends[1], y1, rd], own);
        }
        // ceiling joists tie the feet of the rafters
        for &u in &us {
            let u = u + rw + 0.0005;
            if u + rw < len + 0.07 {
                self.stick(&flat, kind(PartKind::Joist, Material::Timber), 1, [u, -0.07, 0.0], [u + rw, span + 0.07, 0.14], own);
                // batts on the ceiling below
                let next = u + RAFTER_SPACING - 2.0 * rw - 0.02;
                if next < len {
                    self.stick(&flat, kind(PartKind::Insulation, Material::Insulation), 1, [u + rw + 0.002, 0.08, 0.001], [next, span - 0.08, 0.20], own);
                }
            }
        }
        // gable ends in rows, so their edge follows the slope under the overhang
        let paint = siding_paint(b.seed);
        for (end, u_out, sign) in [(ends[0], -0.07, -1.0), (ends[1], len + 0.07, 1.0)] {
            if end < 0.0 {
                continue;
            }
            let rows = (rise / 0.18).ceil() as usize;
            for i in 0..rows {
                let (a, z) = (i as f64 * 0.18, (i + 1) as f64 * 0.18);
                let w = half - (z.min(rise) - 0.02).max(0.0) / r.pitch;
                if w < 0.08 {
                    continue;
                }
                let (v0, v1) = (half - 0.07 - w, half - 0.07 + w);
                let (p, q) = (u_out, u_out + sign * 0.011);
                self.stick(&flat, kind(PartKind::Sheathing, Material::Osb), 1, [p.min(q), v0, a], [p.max(q), v1, z], own);
                let (p, q) = (q, q + sign * 0.013);
                self.stick(&flat, Kind { paint, ..kind(PartKind::Siding, Material::Siding) }, 1, [p.min(q), v0, a], [p.max(q), v1, z], own);
            }
            // studs behind them
            let mut v = 0.4;
            while v < span - 0.2 {
                let h = (half - (v + 0.019 - (half - 0.07)).abs()) * r.pitch - seat - 0.03;
                if h > 0.25 {
                    let (p, q) = (u_out, u_out - sign * 0.038);
                    self.stick(&flat, kind(PartKind::Stud, Material::Timber), 2, [p.min(q), v, 0.0], [p.max(q), v + 0.038, h], own);
                }
                v += 0.61;
            }
        }
        let _ = s;
    }
}

/// Floor finish thickness; the deck lies this far under the finished floor.
const FINISH: f64 = 0.012;

/// Timber floors under a flat roof: the shops of a main street, between two brick side walls.
fn between_party_walls(b: &Building) -> bool {
    b.construction == Construction::TimberFrame
        && b.roofs
            .iter()
            .any(|r| matches!(r.shape, RoofShape::Flat { .. }))
}

/// First side of an outline that is neither level nor upright on the plan.
fn slanted(outline: &[P2]) -> Option<usize> {
    (0..outline.len()).find(|&i| {
        let (a, b) = (outline[i], outline[(i + 1) % outline.len()]);
        (a[0] - b[0]).abs() > 1e-6 && (a[1] - b[1]).abs() > 1e-6
    })
}

/// Paint of the outside boards.
fn siding_paint(seed: u64) -> [f32; 3] {
    const C: [[f32; 3]; 6] = [
        [0.74, 0.73, 0.69],
        [0.33, 0.42, 0.47],
        [0.46, 0.50, 0.38],
        [0.70, 0.60, 0.42],
        [0.52, 0.18, 0.14],
        [0.60, 0.63, 0.64],
    ];
    C[(mix(seed ^ 0x51d) % 6) as usize]
}

trait SortedPairs {
    fn sorted_pairs(self, t: f64) -> Vec<(f64, f64)>;
}
impl SortedPairs for Vec<f64> {
    /// Gaps between sticks of width `t` that start at the given places.
    fn sorted_pairs(mut self, t: f64) -> Vec<(f64, f64)> {
        self.sort_by(f64::total_cmp);
        self.dedup_by(|a, b| (*a - *b).abs() < t);
        self.windows(2).map(|p| (p[0] + t, p[1])).filter(|(a, b)| b - a > 0.02).collect()
    }
}

/// How much a layer at offset `o` (left positive) is shortened at one end of a wall.
fn end(st: &Storey, w: &Wall, p: P2, start: bool, o: f64) -> f64 {
    let same = |a: P2, b: P2| (a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4;
    let len = w.length().max(1e-9);
    // direction out of the wall at this end
    let sign = if start { -1.0 } else { 1.0 };
    let out = [(w.b[0] - w.a[0]) / len * sign, (w.b[1] - w.a[1]) / len * sign];
    let mut through = false;
    let mut cross: Vec<(&Wall, P2, f64)> = Vec::new();
    for q in st.walls.iter().filter(|q| q.id != w.id) {
        let far = if same(q.a, p) {
            q.b
        } else if same(q.b, p) {
            q.a
        } else {
            continue;
        };
        let l = (far[0] - p[0]).hypot(far[1] - p[1]).max(1e-9);
        let d = [(far[0] - p[0]) / l, (far[1] - p[1]) / l];
        let dot = d[0] * out[0] + d[1] * out[1];
        if dot > 0.999 {
            through = true;
        } else if dot.abs() < 0.9 {
            cross.push((q, d, dot));
        }
    }
    let Some(&(q, d, dot)) = cross.first() else { return 0.0 };
    let rank = |w: &Wall, through: bool| (w.is_exterior(), through, w.load_bearing, w.assembly.thickness() > 0.15);
    let cross_through = cross.len() > 1;
    if through && (!cross_through || rank(w, true) >= rank(q, true)) {
        return 0.0;
    }
    if cross_through || q.is_exterior() && !w.is_exterior() {
        // butt against the wall that runs past
        return cross.iter().map(|c| c.0.assembly.thickness()).fold(0.0, f64::max) / 2.0;
    }
    if w.is_exterior() && !q.is_exterior() {
        return 0.0;
    }
    // a corner: mitre. `side` is +1 when the other wall leaves to the left of a to b
    let left = [-(w.b[1] - w.a[1]) / len, (w.b[0] - w.a[0]) / len];
    let side = if d[0] * left[0] + d[1] * left[1] > 0.0 { 1.0 } else { -1.0 };
    // half the turn: 1 at a square corner
    o * side * ((1.0 - dot).max(0.0) / (1.0 + dot)).sqrt()
}

/// Distance from `p` to the line from `a` to `b`.
fn off_edge(a: P2, b: P2, p: P2) -> f64 {
    let d = [b[0] - a[0], b[1] - a[1]];
    let t = (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / (d[0] * d[0] + d[1] * d[1]).max(1e-12)).clamp(0.0, 1.0);
    (p[0] - a[0] - d[0] * t).hypot(p[1] - a[1] - d[1] * t)
}

#[cfg(test)]
mod tests {
    use super::segments;

    /// Two openings of one height ask for the same cuts; the sheet still covers all of its length.
    #[test]
    fn equal_openings_leave_no_gap_in_a_sheet() {
        let s = segments(0.0, 3.1, 1.22, 0.6, &[0.62, 2.32, 0.62, 2.32]);
        assert!(s.windows(2).all(|w| (w[0].b - w[1].a).abs() < 1e-9), "{s:?}");
        assert!(s[0].a == 0.0 && (s[s.len() - 1].b - 3.1).abs() < 1e-9);
    }
}
