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
        let mut m = self.drawn.clone();
        let mut done = vec![false; m.positions.len()];
        for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
            let k = self.mover[p as usize];
            let (Some(from), Some(to)) = (self.frame.parts.get(k), now.get(k)) else {
                continue;
            };
            let turn = to.rotation * from.rotation.inverse();
            for i in t.map(|i| i as usize) {
                if !done[i] {
                    done[i] = true;
                    m.positions[i] = to.center + turn * (m.positions[i] - from.center);
                    m.normals[i] = turn * m.normals[i];
                }
            }
        }
        // a part of the frame that broke to another size is drawn anew
        let other = |k: usize| k < self.first && now[k].half != self.frame.parts[k].half;
        // the lawn and the letter box have no part and stay
        let stays = |p: u32| {
            let k = self.mover[p as usize];
            k == usize::MAX || !(gone[k] || other(k))
        };
        let keep: Vec<bool> = m.piece_of.iter().map(|&p| stays(p)).collect();
        let mut k = keep.iter();
        m.triangles.retain(|_| *k.next().expect("one each"));
        m.piece_of.retain(|&p| stays(p));
        for k in (0..self.first).filter(|&k| !gone[k] && other(k)) {
            self.skin.rough(&mut m, &now[k]);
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
    Breakable { frame, first, skin, drawn, mover }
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
    while !loose.is_empty() {
        let waiting: HashSet<u32> = loose.iter().map(|&k| f.joints[k].a).collect();
        let before = loose.len();
        loose.retain(|&k| {
            let p = f.parts[f.joints[k].a as usize];
            let rim: Vec<Vec3> = (0..27)
                .map(|i| Vec3::new((i % 3) as f32, (i / 3 % 3) as f32, (i / 9) as f32) - 1.0)
                .map(|c| p.center + p.rotation * (c * p.half))
                .collect();
            let near = f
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
                    // a small part inside a large one, such as a wheel in its arch
                    let inner = p.rotation.inverse() * (q.center - p.center);
                    let inner = p.center + p.rotation * inner.clamp(-p.half, p.half);
                    rim.iter().copied().chain([inner]).map(move |r| {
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
            let j = &mut f.joints[k];
            j.b = host;
            j.at = at;
            j.normal = (at - p.center).normalize_or(Vec3::NEG_Z);
            false
        });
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
