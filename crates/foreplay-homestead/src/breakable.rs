// SPDX-License-Identifier: MPL-2.0
//! A finished house as parts that break. Outside: bricks, boards, casings, shutters, windows,
//! gutters, shingles, chimney and porch. Inside: floor boards, tiles, trim, doors, stairs and
//! furniture. All of it is fixed to the studs, decks and rafters behind.

use crate::dress::{self, DressOptions};
use crate::look::Look;
use crate::mesh::{HouseMesh, Piece};
use crate::{mainstreet, masonry, things, yard};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_hometown::assembly::Material;
use foreplay_hometown::frame::{self, Detail};
use foreplay_hometown::model::{Building, Construction, FloorFinish, Id};
use foreplay_hometown::parts::{BARE, Board, Frame, GROUND, Part, PartKind};
use std::collections::HashSet;

/// How far behind a piece its nail or mortar may find hold, metres.
const REACH: f32 = 0.32;
/// Level the footings stand on.
const FOOTING: f32 = -0.45;

/// The drawn finishes of a house and the same pieces as parts, in the same order.
#[derive(Clone, Debug, Default)]
pub struct Skin {
    pub mesh: HouseMesh,
    pub parts: Vec<Part>,
    /// Piece of the mesh that each part moves.
    pub piece: Vec<u32>,
    /// Rooms whose floor is one wide sheet and is left to the frame.
    pub plain_floors: HashSet<Id>,
    /// Rooms with wallpaper.
    pub papered: HashSet<Id>,
}

/// A house ready for a `Wreck` of Hometown: its frame with its finishes hung on it.
#[derive(Clone, Debug, Default)]
pub struct Breakable {
    pub frame: Frame,
    /// Parts of the frame from here on are the pieces of `skin`.
    pub first: usize,
    pub skin: Skin,
    /// Everything as it is drawn while it stands: a little crooked, where the parts are straight.
    drawn: HouseMesh,
    /// Part that moves each piece of `drawn`; `usize::MAX` for the garden.
    mover: Vec<usize>,
    /// Contiguous triangle runs `(piece_id, start, end)` in `drawn.triangles`.
    piece_runs: Vec<(u32, u32, u32)>,
}

#[derive(Clone, Copy)]
struct PieceDelta {
    from: Vec3,
    to: Vec3,
    turn: Quat,
}

fn build_piece_runs(piece_of: &[u32]) -> Vec<(u32, u32, u32)> {
    let mut runs = Vec::new();
    let mut start = 0usize;
    while start < piece_of.len() {
        let p = piece_of[start];
        let mut end = start + 1;
        while end < piece_of.len() && piece_of[end] == p {
            end += 1;
        }
        runs.push((p, start as u32, end as u32));
        start = end;
    }
    runs
}

impl Breakable {
    /// The standing house as it is drawn, and for each piece of that mesh the part of the frame
    /// that carries it. The garden has none: `usize::MAX`.
    #[must_use]
    pub fn standing(&self) -> (&HouseMesh, &[usize]) {
        (&self.drawn, &self.mover)
    }

    /// Draws the house with its parts where they are now, such as in a
    /// `Wreck` of Hometown.
    #[must_use]
    pub fn draw(&self, now: &[Part], gone: &[bool]) -> HouseMesh {
        let is_gone = |k: usize| gone.get(k).copied().unwrap_or(false);
        let is_other = |k: usize| {
            k < self.first
                && now
                    .get(k)
                    .zip(self.frame.parts.get(k))
                    .is_some_and(|(to, from)| to.half != from.half)
        };

        let mut piece_delta: Vec<Option<PieceDelta>> = vec![None; self.mover.len()];
        let mut piece_stays = vec![true; self.mover.len()];
        let mut any_moved = false;
        let mut any_dropped = false;
        for (p, &k) in self.mover.iter().enumerate() {
            if k == usize::MAX {
                continue;
            }
            if is_gone(k) || is_other(k) {
                piece_stays[p] = false;
                any_dropped = true;
                continue;
            }
            let (Some(from), Some(to)) = (self.frame.parts.get(k), now.get(k)) else {
                continue;
            };
            if to.center != from.center || to.rotation != from.rotation {
                let turn = to.rotation * from.rotation.inverse();
                piece_delta[p] = Some(PieceDelta {
                    from: from.center,
                    to: to.center,
                    turn,
                });
                any_moved = true;
            }
        }

        let (triangles, piece_of) = if !any_dropped {
            (self.drawn.triangles.clone(), self.drawn.piece_of.clone())
        } else {
            let kept_tris: usize = self
                .piece_runs
                .iter()
                .filter(|&&(p, _, _)| piece_stays.get(p as usize).copied().unwrap_or(true))
                .map(|&(_, s, e)| (e - s) as usize)
                .sum();
            let mut tris = Vec::with_capacity(kept_tris);
            let mut pof = Vec::with_capacity(kept_tris);
            let mut span_start: Option<usize> = None;
            let mut span_end = 0usize;
            for &(p, start, end) in &self.piece_runs {
                if !piece_stays.get(p as usize).copied().unwrap_or(true) {
                    if let Some(s) = span_start.take() {
                        tris.extend_from_slice(&self.drawn.triangles[s..span_end]);
                        pof.extend_from_slice(&self.drawn.piece_of[s..span_end]);
                    }
                    continue;
                }
                let (s, e) = (start as usize, end as usize);
                match span_start {
                    Some(_) if span_end == s => span_end = e,
                    Some(prev_s) => {
                        tris.extend_from_slice(&self.drawn.triangles[prev_s..span_end]);
                        pof.extend_from_slice(&self.drawn.piece_of[prev_s..span_end]);
                        span_start = Some(s);
                        span_end = e;
                    }
                    None => {
                        span_start = Some(s);
                        span_end = e;
                    }
                }
            }
            if let Some(s) = span_start {
                tris.extend_from_slice(&self.drawn.triangles[s..span_end]);
                pof.extend_from_slice(&self.drawn.piece_of[s..span_end]);
            }
            (tris, pof)
        };

        let mut m = HouseMesh {
            positions: self.drawn.positions.clone(),
            normals: self.drawn.normals.clone(),
            local: self.drawn.local.clone(),
            triangles,
            piece_of,
            pieces: self.drawn.pieces.clone(),
            stains: self.drawn.stains.clone(),
            murals: self.drawn.murals.clone(),
            plants: self.drawn.plants.clone(),
            age: self.drawn.age,
            by_hand: self.drawn.by_hand,
        };

        if any_moved {
            let mut local_seen: Vec<u32> = Vec::new();
            let mut stamp = 0u32;
            let mut fallback_seen: HashSet<u32> = HashSet::new();
            for &(p, start, end) in &self.piece_runs {
                let Some(delta) = piece_delta.get(p as usize).copied().flatten() else {
                    continue;
                };
                let tris = &self.drawn.triangles[start as usize..end as usize];
                if tris.is_empty() {
                    continue;
                }
                let mut lo = u32::MAX;
                let mut hi = 0u32;
                for t in tris {
                    for &v in t {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
                let span = (hi - lo) as usize + 1;
                if span <= 65_536 {
                    stamp = stamp.wrapping_add(1);
                    if stamp == 0 {
                        local_seen.fill(0);
                        stamp = 1;
                    }
                    if local_seen.len() < span {
                        local_seen.resize(span, 0);
                    }
                    for t in tris {
                        for &v in t {
                            let idx = (v - lo) as usize;
                            if local_seen[idx] != stamp {
                                local_seen[idx] = stamp;
                                let vi = v as usize;
                                m.positions[vi] =
                                    delta.to + delta.turn * (m.positions[vi] - delta.from);
                                m.normals[vi] = delta.turn * m.normals[vi];
                            }
                        }
                    }
                } else {
                    fallback_seen.clear();
                    for t in tris {
                        for &v in t {
                            if fallback_seen.insert(v) {
                                let vi = v as usize;
                                m.positions[vi] =
                                    delta.to + delta.turn * (m.positions[vi] - delta.from);
                                m.normals[vi] = delta.turn * m.normals[vi];
                            }
                        }
                    }
                }
            }
        }

        let limit = self.first.min(now.len());
        for k in 0..limit {
            if !is_gone(k) && is_other(k) {
                self.skin.rough(&mut m, &now[k]);
            }
        }
        m
    }
}

impl Skin {
    /// Draws a part of the frame, which the finishes cover or leave open.
    fn rough(&self, m: &mut HouseMesh, p: &Part) {
        let (look, color) = dress::finish(p, true).unwrap_or_else(|| plain(p));
        let look = if p.kind == PartKind::Drywall && self.papered.contains(&p.owner.room) {
            Look::Papered
        } else {
            look
        };
        dress::solid(m, p, look, color);
    }
}

/// Look of a part that the finished house draws in another way.
fn plain(p: &Part) -> (Look, [f32; 3]) {
    let paint = |c: [f32; 3]| if p.paint[0] < 0.0 { c } else { p.paint };
    match p.material {
        Material::Oak | Material::Timber | Material::Laminate if p.paint[0] < 0.0 => {
            (Look::Varnish, dress::OAK)
        }
        Material::Fabric => (Look::Fabric, paint([0.4, 0.4, 0.42])),
        Material::Carpet => (Look::Carpet, paint([0.5, 0.46, 0.40])),
        Material::Glass => (Look::Glass, [0.9; 3]),
        Material::Ceramic => (Look::Porcelain, paint([0.85; 3])),
        Material::Tile => (Look::Tile, paint([0.7; 3])),
        Material::Steel | Material::Aluminium | Material::MetalStud => {
            (Look::Steel, paint([0.55; 3]))
        }
        Material::Leaf => (Look::Leaf, paint([0.10, 0.20, 0.06])),
        _ => (Look::Paint, paint([0.7, 0.69, 0.66])),
    }
}

/// Every piece of a finished house that can come off. Without `furniture` the rooms are left out.
#[must_use]
pub fn skin(b: &Building, options: &DressOptions) -> Skin {
    let mut m = HouseMesh {
        age: options.age,
        by_hand: masonry::by_hand(b),
        ..HouseMesh::default()
    };
    for s in 0..b.storeys.len() {
        for w in 0..b.storeys[s].walls.len() {
            let wall = &b.storeys[s].walls[w];
            if !wall.is_exterior() {
                if options.furniture {
                    dress::openings(b, s, w, &mut m);
                }
                continue;
            }
            dress::openings(b, s, w, &mut m);
            if mainstreet::is_shopfront(b, s, wall) {
                mainstreet::front(b, s, w, &mut dress::wall_pen(b, s, w, &mut m));
            } else if masonry::is_brick(b, wall) {
                masonry::wall(b, s, w, dress::HALF, &mut dress::wall_pen(b, s, w, &mut m));
            } else {
                dress::siding(b, s, w, &mut m);
            }
        }
        if options.furniture {
            dress::floors(b, s, &mut m);
            for r in 0..b.storeys[s].rooms.len() {
                dress::trim(b, s, r, &mut m);
            }
            for i in 0..b.storeys[s].stairs.len() {
                dress::stairs(b, s, i, &mut m);
            }
            things::furnish(b, s, &mut m);
        }
    }
    dress::outside(b, &mut m);
    let garden = m.pieces.len();
    if options.yard {
        yard::yard(b, options.grass, &mut m);
    }

    m.wear_down(&dress::levels(b));
    let boxes = boxes(&m);
    let mut out = Skin {
        papered: b
            .storeys
            .iter()
            .flat_map(|s| &s.rooms)
            .filter(|r| dress::wallpaper(b, r.kind))
            .map(|r| r.id)
            .collect(),
        ..Skin::default()
    };
    let mut sheets = Vec::new();
    for (i, (piece, place)) in m.pieces.iter().zip(boxes).enumerate() {
        let Some((center, rotation, half)) = place else {
            continue;
        };
        // of the yard only the porch belongs to the house
        if i >= garden && (!built(piece.look) || !beside(b, center)) {
            continue;
        }
        if i < garden && sheet(piece, half) {
            sheets.push(i as u32);
            if piece.look == Look::Carpet {
                out.plain_floors.insert(piece.owner.room);
            }
            continue;
        }
        let (material, paint) = stuff(piece);
        out.parts.push(Part {
            kind: PartKind::Facing,
            material,
            center,
            rotation,
            half,
            board: Board {
                size: half * 2.0,
                offset: Vec3::ZERO,
                seed: piece.seed,
            },
            paint,
            owner: piece.owner,
            ..Part::default()
        });
        out.piece.push(i as u32);
    }
    let sheets: HashSet<u32> = sheets.into_iter().collect();
    let mut keep = m.piece_of.iter().map(|p| !sheets.contains(p));
    m.triangles.retain(|_| keep.next().expect("one each"));
    m.piece_of.retain(|p| !sheets.contains(p));
    out.mesh = m;
    out
}

/// A floor as wide as its room cannot fall in one piece: Hometown's, cut into parts, stays.
fn sheet(p: &Piece, half: Vec3) -> bool {
    let mut h = half.to_array();
    h.sort_by(f32::total_cmp);
    p.owner.item == Id::NONE
        && p.owner.wall == Id::NONE
        && p.owner.room != Id::NONE
        && h[1] > 0.6
        && matches!(p.look, Look::Carpet | Look::Concrete)
}

/// The frame of a house with its finishes, joined and standing.
#[must_use]
pub fn breakable(b: &Building, detail: Detail, options: &DressOptions) -> Breakable {
    let skin = skin(b, options);
    let exterior: HashSet<Id> = b
        .storeys
        .iter()
        .flat_map(|s| &s.walls)
        .filter(|w| w.is_exterior())
        .map(|w| w.id)
        .collect();
    // garages keep their bare floor too
    let plain = |id: Id| {
        skin.plain_floors.contains(&id)
            || b.room(id)
                .is_none_or(|r| r.1.finishes.floor == FloorFinish::Bare)
    };
    let inside = options.furniture;
    let mut frame = frame::pieces(b, detail);
    // the plain boards, windows, shingles and furniture make way for the finished ones
    frame.parts.retain(|p| {
        let outer = inside || exterior.contains(&p.owner.wall);
        match p.kind {
            PartKind::Siding => false,
            PartKind::WindowFrame | PartKind::Glass | PartKind::DoorLeaf => !outer,
            PartKind::Trim => !outer && p.owner.storey as usize != b.storeys.len(),
            PartKind::Stair | PartKind::Item => !inside,
            PartKind::FloorFinish => !inside || plain(p.owner.room),
            PartKind::RoofSheet => p.material != Material::Shingle,
            _ => true,
        }
    });
    frame.join(if b.construction == Construction::TimberFrame {
        FOOTING
    } else {
        0.0
    });
    frame.prune();
    let first = frame.face(&skin.parts, REACH);
    hold(&mut frame, first);
    let mut drawn = skin.mesh.clone();
    let mut mover = vec![usize::MAX; drawn.pieces.len()];
    for (k, &p) in skin.piece.iter().enumerate() {
        mover[p as usize] = first + k;
    }
    for (k, p) in frame.parts[..first].iter().enumerate() {
        skin.rough(&mut drawn, p);
        mover.resize(drawn.pieces.len(), k);
    }
    drawn.never_flat(b.seed, masonry::by_hand(b));
    let piece_runs = build_piece_runs(&drawn.piece_of);
    Breakable { frame, first, skin, drawn, mover, piece_runs }
}

/// Fixes wide pieces, such as the panes of a sliding door, by their edges: their middles are too
/// far from anything.
fn hold(f: &mut Frame, first: usize) {
    let mut loose: Vec<usize> = (0..f.joints.len())
        .filter(|&k| {
            let j = &f.joints[k];
            let low = |p: &Part| p.center.z - p.reach().z;
            j.b == GROUND && j.a as usize >= first && low(&f.parts[j.a as usize]) > 0.25
        })
        .collect();
    if loose.is_empty() {
        return;
    }

    const CELL: f32 = 0.6;
    const INV_CELL: f32 = 1.0 / CELL;
    const BUCKETS: usize = 16_384;
    const MASK: usize = BUCKETS - 1;
    const MAX_CELLS_PER_PART: i64 = 32;
    const HOLD_DIST: f32 = 0.15;
    const HOLD_DIST_SQ: f32 = HOLD_DIST * HOLD_DIST;

    #[inline]
    fn cell_bucket(cx: i32, cy: i32, cz: i32) -> usize {
        let h = (cx as u32).wrapping_mul(73_856_093)
            ^ (cy as u32).wrapping_mul(19_349_663)
            ^ (cz as u32).wrapping_mul(83_492_791);
        (h.wrapping_mul(0x9e37_79b1) as usize) & MASK
    }

    #[inline]
    fn cell_coord(v: f32) -> i32 {
        (v * INV_CELL).floor().clamp(-1e7, 1e7) as i32
    }

    let n = f.parts.len();
    let mut waiting = vec![false; n];
    for &k in &loose {
        waiting[f.joints[k].a as usize] = true;
    }

    // Precompute AABB bounds and bounding sphere radius for non-Item parts, and index into a flat CSR spatial hash.
    let mut part_bounds: Vec<(Vec3, Vec3, f32)> = Vec::with_capacity(n);
    let mut cell_boxes: Vec<([i32; 6], bool)> = Vec::with_capacity(n);
    let mut counts = vec![0u32; BUCKETS];
    let mut large: Vec<u32> = Vec::new();
    for (i, q) in f.parts.iter().enumerate() {
        let r = q.reach();
        let lo = q.center - r;
        let hi = q.center + r;
        let rad = q.half.length();
        part_bounds.push((lo, hi, rad));
        if q.kind == PartKind::Item || !lo.is_finite() || !hi.is_finite() {
            cell_boxes.push(([0; 6], false));
            continue;
        }
        let x0 = cell_coord(lo.x);
        let y0 = cell_coord(lo.y);
        let z0 = cell_coord(lo.z);
        let x1 = cell_coord(hi.x);
        let y1 = cell_coord(hi.y);
        let z1 = cell_coord(hi.z);
        let span = i64::from(x1 - x0 + 1)
            .saturating_mul(i64::from(y1 - y0 + 1))
            .saturating_mul(i64::from(z1 - z0 + 1));
        if span <= MAX_CELLS_PER_PART {
            for cz in z0..=z1 {
                for cy in y0..=y1 {
                    for cx in x0..=x1 {
                        counts[cell_bucket(cx, cy, cz)] += 1;
                    }
                }
            }
            cell_boxes.push(([x0, y0, z0, x1, y1, z1], true));
        } else {
            large.push(i as u32);
            cell_boxes.push(([0; 6], false));
        }
    }

    let mut offsets = vec![0u32; BUCKETS + 1];
    for b in 0..BUCKETS {
        offsets[b + 1] = offsets[b] + counts[b];
    }
    let mut entries = vec![0u32; offsets[BUCKETS] as usize];
    let mut cursor = offsets[..BUCKETS].to_vec();
    for (i, &(cb, indexed)) in cell_boxes.iter().enumerate() {
        if !indexed {
            continue;
        }
        for cz in cb[2]..=cb[5] {
            for cy in cb[1]..=cb[4] {
                for cx in cb[0]..=cb[3] {
                    let b = cell_bucket(cx, cy, cz);
                    entries[cursor[b] as usize] = i as u32;
                    cursor[b] += 1;
                }
            }
        }
    }

    let mut seen = vec![0u32; n];
    let mut stamp = 0u32;
    let mut newly_attached: Vec<usize> = Vec::new();

    while !loose.is_empty() {
        let before = loose.len();
        newly_attached.clear();
        loose.retain(|&k| {
            let a_idx = f.joints[k].a as usize;
            let p = f.parts[a_idx];
            let p_inv = p.rotation.inverse();
            let (p_lo, p_hi, p_rad) = part_bounds[a_idx];
            let q_lo = p_lo - Vec3::splat(HOLD_DIST);
            let q_hi = p_hi + Vec3::splat(HOLD_DIST);
            let rim: [Vec3; 27] = std::array::from_fn(|i| {
                let c = Vec3::new((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - 1.0;
                p.center + p.rotation * (c * p.half)
            });

            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                seen.fill(0);
                stamp = 1;
            }

            let mut best_d2 = f32::INFINITY;
            let mut best_host = u32::MAX;
            let mut best_at = Vec3::ZERO;

            let mut test_candidate = |i_u32: u32| {
                let i = i_u32 as usize;
                if waiting[i] || seen[i] == stamp {
                    return;
                }
                seen[i] = stamp;
                let (b_lo, b_hi, q_rad) = part_bounds[i];
                if b_hi.x < q_lo.x
                    || b_lo.x > q_hi.x
                    || b_hi.y < q_lo.y
                    || b_lo.y > q_hi.y
                    || b_hi.z < q_lo.z
                    || b_lo.z > q_hi.z
                {
                    return;
                }
                let q = &f.parts[i];
                let max_far = q_rad + p_rad + 0.1;
                if (q.center - p.center).length_squared() >= max_far * max_far {
                    return;
                }
                let q_inv = q.rotation.inverse();
                let inner_local = p_inv * (q.center - p.center);
                let inner = p.center + p.rotation * inner_local.clamp(-p.half, p.half);
                for r in rim.into_iter().chain([inner]) {
                    let local = q_inv * (r - q.center);
                    let at = q.center + q.rotation * local.clamp(-q.half, q.half);
                    let d2 = at.distance_squared(r);
                    if d2 < best_d2 || (d2 == best_d2 && i_u32 < best_host) {
                        best_d2 = d2;
                        best_host = i_u32;
                        best_at = at;
                    }
                }
            };

            let x0 = cell_coord(q_lo.x);
            let y0 = cell_coord(q_lo.y);
            let z0 = cell_coord(q_lo.z);
            let x1 = cell_coord(q_hi.x);
            let y1 = cell_coord(q_hi.y);
            let z1 = cell_coord(q_hi.z);
            for cz in z0..=z1 {
                for cy in y0..=y1 {
                    for cx in x0..=x1 {
                        let b = cell_bucket(cx, cy, cz);
                        let start = offsets[b] as usize;
                        let end = offsets[b + 1] as usize;
                        for &cand in &entries[start..end] {
                            test_candidate(cand);
                        }
                    }
                }
            }
            for &cand in &large {
                test_candidate(cand);
            }

            if best_host == u32::MAX || best_d2 > HOLD_DIST_SQ {
                return true;
            }
            let j = &mut f.joints[k];
            j.b = best_host;
            j.at = best_at;
            j.normal = (best_at - p.center).normalize_or(Vec3::NEG_Z);
            newly_attached.push(a_idx);
            false
        });
        for &a_idx in &newly_attached {
            waiting[a_idx] = false;
        }
        if loose.len() == before {
            break;
        }
    }
}

/// Part of a building, not of a garden.
fn built(look: Look) -> bool {
    !matches!(
        look,
        Look::Lawn
            | Look::Soil
            | Look::Bed
            | Look::Ground
            | Look::Leaf
            | Look::Asphalt
            | Look::Water
    )
}

/// Close enough to the walls to be the porch, not the path or the letter box.
fn beside(b: &Building, p: Vec3) -> bool {
    b.storeys.first().is_some_and(|s| {
        s.outlines.iter().any(|o| {
            let (lo, hi) = foreplay_hometown::model::bounds(o);
            let dx = (lo[0] as f32 - p.x).max(p.x - hi[0] as f32).max(0.0);
            let dy = (lo[1] as f32 - p.y).max(p.y - hi[1] as f32).max(0.0);
            dx.hypot(dy) < 2.6 && p.z > 0.02
        })
    })
}

fn stuff(p: &Piece) -> (Material, [f32; 3]) {
    let paint = p.color.to_array();
    match p.look {
        Look::Brick => (Material::Brick, paint),
        Look::Stone | Look::Concrete | Look::Tile => (Material::Concrete, paint),
        Look::Shingle | Look::Slate => (Material::Shingle, paint),
        Look::Siding => (Material::Siding, paint),
        Look::Glass | Look::Mirror => (Material::Glass, BARE),
        Look::Osb => (Material::Osb, BARE),
        Look::Varnish | Look::Floorboard => (Material::Oak, paint),
        Look::Steel | Look::Brass | Look::BlackMetal | Look::Chrome => (Material::Steel, paint),
        Look::Fabric | Look::Carpet | Look::Leather => (Material::Fabric, paint),
        Look::Plastic | Look::Glow => (Material::Plastic, paint),
        Look::Paper => (Material::Paper, paint),
        _ => (Material::Timber, paint),
    }
}

/// Middle, turn and half size of the box around each piece, along the piece's own axes.
fn boxes(m: &HouseMesh) -> Vec<Option<(Vec3, Quat, Vec3)>> {
    // the largest triangle of a piece tells how the piece is turned
    let mut largest = vec![(0.0f32, [0u32; 3]); m.pieces.len()];
    for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
        let q = t.map(|i| m.local[i as usize]);
        let area = (q[1] - q[0]).cross(q[2] - q[0]).length();
        if area > largest[p as usize].0 {
            largest[p as usize] = (area, *t);
        }
    }
    let axes = |q: [Vec3; 3]| {
        let x = (q[1] - q[0]).normalize();
        let z = (q[1] - q[0]).cross(q[2] - q[0]).normalize();
        Mat3::from_cols(x, z.cross(x), z)
    };
    let turns: Vec<Option<Quat>> = largest
        .iter()
        .map(|&(area, t)| {
            let world = t.map(|i| m.positions[i as usize]);
            let local = t.map(|i| m.local[i as usize]);
            let turn = axes(world) * axes(local).transpose();
            (area > 1e-9 && turn.is_finite()).then(|| Quat::from_mat3(&turn).normalize())
        })
        .collect();
    let mut range = vec![(Vec3::MAX, Vec3::MIN); m.pieces.len()];
    for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
        let Some(turn) = turns[p as usize] else {
            continue;
        };
        let r = &mut range[p as usize];
        for i in t {
            let v = turn.inverse() * m.positions[*i as usize];
            *r = (r.0.min(v), r.1.max(v));
        }
    }
    turns
        .iter()
        .zip(range)
        .map(|(turn, (lo, hi))| {
            let turn = (*turn)?;
            Some((
                turn * ((lo + hi) / 2.0),
                turn,
                ((hi - lo) / 2.0).max(Vec3::splat(5e-4)),
            ))
        })
        .collect()
}

#[cfg(test)]
mod bench_tests {
    use super::*;
    use crate::plan::{HouseBrief, HouseForm, house};

    #[test]
    fn victorian_breakable_and_draw_timing() {
        let b = house(&HouseBrief {
            seed: 1,
            ..HouseBrief::new(HouseForm::Victorian)
        });
        let detail = Detail::for_building(&b);
        let opts = DressOptions::default();

        // Measure full breakable()
        let t_brk = std::time::Instant::now();
        let h = breakable(&b, detail, &opts);
        let brk_ms = t_brk.elapsed().as_secs_f64() * 1000.0;

        // Benchmark hold() when 400 upper finishes are detached onto GROUND
        let mut f_stress = h.frame.clone();
        let mut detached = 0usize;
        for j in &mut f_stress.joints {
            if detached < 400
                && j.a as usize >= h.first
                && f_stress.parts[j.a as usize].center.z - f_stress.parts[j.a as usize].reach().z
                    > 0.25
            {
                j.b = GROUND;
                detached += 1;
            }
        }
        let t_stress = std::time::Instant::now();
        hold(&mut f_stress, h.first);
        let hold_stress_ms = t_stress.elapsed().as_secs_f64() * 1000.0;
        let stress_reattached = f_stress
            .joints
            .iter()
            .filter(|j| j.a as usize >= h.first && j.b != GROUND)
            .count();

        // Measure Breakable::draw() with ~1% moved parts and ~0.5% gone parts
        let mut now = h.frame.parts.clone();
        let mut gone = vec![false; now.len()];
        for (i, p) in now.iter_mut().enumerate() {
            if i % 100 == 0 {
                p.center += Vec3::new(0.05, -0.03, 0.02);
                p.rotation = Quat::from_rotation_z(0.1) * p.rotation;
            }
            if i % 200 == 1 {
                gone[i] = true;
            }
        }
        let iters = if cfg!(debug_assertions) { 1u32 } else { 3u32 };
        let t_draw = std::time::Instant::now();
        let mut tri_count = 0usize;
        for _ in 0..iters {
            let m = h.draw(&now, &gone);
            tri_count = m.triangles.len();
        }
        let draw_ms = t_draw.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);

        println!(
            "Victorian: hold_400={hold_stress_ms:.2} ms (reattached={stress_reattached}), breakable={brk_ms:.2} ms, draw={draw_ms:.2} ms/frame (tris={tri_count})"
        );
        assert!(tri_count > 0);
        assert_eq!(stress_reattached, h.skin.parts.len());
    }

    #[test]
    fn draw_handles_short_now_and_gone_slices_and_matches_transforms() {
        let b = house(&HouseBrief {
            seed: 1,
            ..HouseBrief::new(HouseForm::Ranch)
        });
        let h = breakable(&b, Detail::for_building(&b), &DressOptions::default());

        // Short / empty slices must never panic OOB
        let m_empty = h.draw(&[], &[]);
        assert_eq!(m_empty.triangles.len(), h.drawn.triangles.len());
        let m_short_now = h.draw(&h.frame.parts[..1.min(h.frame.parts.len())], &[]);
        assert_eq!(m_short_now.triangles.len(), h.drawn.triangles.len());
        let m_short_gone = h.draw(&h.frame.parts, &[true]);
        assert!(m_short_gone.triangles.len() <= h.drawn.triangles.len());

        // Verify moved, gone, and resized (frame) parts transform identically to exact per-vertex math
        let mut now = h.frame.parts.clone();
        let mut gone = vec![false; now.len()];
        let moved_k = h.first;
        let gone_k = (h.first + 1).min(now.len() - 1);
        let shift = Vec3::new(0.25, -0.15, 0.4);
        let rot = Quat::from_rotation_z(0.35);
        now[moved_k].center += shift;
        now[moved_k].rotation = rot * now[moved_k].rotation;
        gone[gone_k] = true;
        if h.first > 0 {
            now[0].half *= 0.5;
        }

        let m = h.draw(&now, &gone);
        assert!(m.positions.iter().all(|p| p.is_finite()));
        assert!(m.normals.iter().all(|n| n.is_finite()));
        // Moved piece vertices shifted by exact delta
        let from = h.frame.parts[moved_k];
        let to = now[moved_k];
        let turn = to.rotation * from.rotation.inverse();
        let moved_piece = h.mover.iter().position(|&k| k == moved_k).expect("moved piece");
        let mut checked = 0usize;
        for (t, &p) in h.drawn.triangles.iter().zip(&h.drawn.piece_of) {
            if p as usize == moved_piece {
                for &vi in t {
                    let expected = to.center + turn * (h.drawn.positions[vi as usize] - from.center);
                    assert!(
                        (m.positions[vi as usize] - expected).length() < 1e-4,
                        "mismatch at vertex {vi}"
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 0);
        // Gone piece triangles are omitted
        let gone_piece = h.mover.iter().position(|&k| k == gone_k).expect("gone piece");
        assert!(m.piece_of.iter().all(|&p| p as usize != gone_piece));
    }

    #[test]
    fn hold_spatial_hash_matches_bruteforce_reference() {
        let b = house(&HouseBrief {
            seed: 2,
            ..HouseBrief::new(HouseForm::Ranch)
        });
        let detail = Detail::for_building(&b);
        let opts = DressOptions::default();
        let sk = skin(&b, &opts);
        let mut f = frame::pieces(&b, detail);
        f.join(if b.construction == Construction::TimberFrame {
            FOOTING
        } else {
            0.0
        });
        f.prune();
        let first = f.face(&sk.parts, REACH);
        // Detach 40 upper skin parts onto GROUND so hold() has non-trivial work
        let mut detached = 0usize;
        for j in &mut f.joints {
            if detached < 40
                && j.a as usize >= first
                && f.parts[j.a as usize].center.z - f.parts[j.a as usize].reach().z > 0.25
            {
                j.b = GROUND;
                detached += 1;
            }
        }
        assert_eq!(detached, 40);

        let mut f_fast = f.clone();
        let mut f_ref = f;
        hold(&mut f_fast, first);

        // Brute-force reference implementation matching original O(L*P*28) logic
        let mut loose: Vec<usize> = (0..f_ref.joints.len())
            .filter(|&k| {
                let j = &f_ref.joints[k];
                let low = |p: &Part| p.center.z - p.reach().z;
                j.b == GROUND && j.a as usize >= first && low(&f_ref.parts[j.a as usize]) > 0.25
            })
            .collect();
        while !loose.is_empty() {
            let waiting: HashSet<u32> = loose.iter().map(|&k| f_ref.joints[k].a).collect();
            let before = loose.len();
            loose.retain(|&k| {
                let p = f_ref.parts[f_ref.joints[k].a as usize];
                let rim: [Vec3; 27] = std::array::from_fn(|i| {
                    let c = Vec3::new((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - 1.0;
                    p.center + p.rotation * (c * p.half)
                });
                let near = f_ref
                    .parts
                    .iter()
                    .enumerate()
                    .filter(|(i, q)| {
                        let far = (q.center - p.center).length();
                        !waiting.contains(&(*i as u32))
                            && q.kind != PartKind::Item
                            && far < q.half.length() + p.half.length() + 0.1
                    })
                    .flat_map(|(i, q)| {
                        let inner = p.rotation.inverse() * (q.center - p.center);
                        let inner = p.center + p.rotation * inner.clamp(-p.half, p.half);
                        rim.into_iter().chain([inner]).map(move |r| {
                            let local = q.rotation.inverse() * (r - q.center);
                            let at = q.center + q.rotation * local.clamp(-q.half, q.half);
                            (at.distance(r), i as u32, at)
                        })
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                let Some((d, host, at)) = near else {
                    return true;
                };
                if d > 0.15 {
                    return true;
                }
                let j = &mut f_ref.joints[k];
                j.b = host;
                j.at = at;
                j.normal = (at - p.center).normalize_or(Vec3::NEG_Z);
                false
            });
            if loose.len() == before {
                break;
            }
        }

        assert_eq!(f_fast.joints.len(), f_ref.joints.len());
        for (i, (a, b)) in f_fast.joints.iter().zip(&f_ref.joints).enumerate() {
            assert_eq!(a.b, b.b, "joint {i} host mismatch: fast={} ref={}", a.b, b.b);
            assert!(
                (a.at - b.at).length() < 1e-4,
                "joint {i} contact mismatch: fast={} ref={}",
                a.at,
                b.at
            );
            assert!(
                (a.normal - b.normal).length() < 1e-4,
                "joint {i} normal mismatch: fast={} ref={}",
                a.normal,
                b.normal
            );
        }
    }
}
