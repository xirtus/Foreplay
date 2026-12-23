// SPDX-License-Identifier: MPL-2.0
//! The outside of a house as parts that break: boards, bricks, casings, shutters, windows,
//! gutters, shingles, chimney and porch, fixed to the studs and rafters behind them.

use crate::dress;
use crate::look::Look;
use crate::mesh::{HouseMesh, Piece};
use crate::{masonry, roof, yard};
use bevy_math::{Mat3, Quat, Vec3};
use foreplay_hometown::assembly::Material;
use foreplay_hometown::frame::{self, Detail};
use foreplay_hometown::model::{Building, Construction, Id};
use foreplay_hometown::parts::{BARE, Board, Frame, GROUND, Part, PartKind};
use std::collections::HashSet;

/// How far behind a piece its nail or mortar may find hold, metres.
const REACH: f32 = 0.32;
/// Level the footings stand on.
const FOOTING: f32 = -0.45;

/// The drawn outside of a house and the same pieces as parts, in the same order.
#[derive(Clone, Debug, Default)]
pub struct Outside {
    pub mesh: HouseMesh,
    pub parts: Vec<Part>,
    /// Piece of the mesh that each part moves.
    pub piece: Vec<u32>,
}

/// A house ready for a `Wreck` of Hometown: its frame with the outside hung on it.
#[derive(Clone, Debug, Default)]
pub struct Breakable {
    pub frame: Frame,
    /// Parts of the frame from here on are the pieces of `outside`.
    pub first: usize,
    pub outside: Outside,
}

impl Breakable {
    /// Draws the house with its parts where they are now, such as in a
    /// `Wreck` of Hometown. Furniture and room trim show as Hometown builds them.
    #[must_use]
    pub fn draw(&self, now: &[Part], gone: &[bool]) -> HouseMesh {
        let mut m = self.outside.mesh.clone();
        let mut part = vec![usize::MAX; m.pieces.len()];
        for (k, &p) in self.outside.piece.iter().enumerate() {
            part[p as usize] = k;
        }
        let mut done = vec![false; m.positions.len()];
        for (t, &p) in m.triangles.iter().zip(&m.piece_of) {
            let Some(from) = self.outside.parts.get(part[p as usize]) else {
                continue;
            };
            let to = &now[self.first + part[p as usize]];
            let turn = to.rotation * from.rotation.inverse();
            for i in t.map(|i| i as usize) {
                if !done[i] {
                    done[i] = true;
                    m.positions[i] = to.center + turn * (m.positions[i] - from.center);
                    m.normals[i] = turn * m.normals[i];
                }
            }
        }
        // the lawn and the letter box have no part and stay
        let stays = |p: u32| {
            let k = part[p as usize];
            k == usize::MAX || !gone[self.first + k]
        };
        let keep: Vec<bool> = m.piece_of.iter().map(|&p| stays(p)).collect();
        let mut k = keep.iter();
        m.triangles.retain(|_| *k.next().expect("one each"));
        m.piece_of.retain(|&p| stays(p));
        for (p, _) in now[..self.first].iter().zip(gone).filter(|(_, g)| !**g) {
            let (look, color) = dress::finish(p, true).unwrap_or_else(|| plain(p));
            dress::solid(&mut m, p, look, color);
        }
        m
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

/// Every piece of the outside that can come off. `grass`: blades per square metre of the lawn
/// that is drawn with it.
#[must_use]
pub fn outside(b: &Building, grass: f32) -> Outside {
    let mut m = HouseMesh::default();
    for s in 0..b.storeys.len() {
        for w in 0..b.storeys[s].walls.len() {
            let wall = &b.storeys[s].walls[w];
            if !wall.is_exterior() {
                continue;
            }
            dress::openings(b, s, w, &mut m);
            if masonry::is_brick(b, wall) {
                masonry::wall(b, s, w, dress::HALF, &mut dress::wall_pen(b, s, w, &mut m));
            } else {
                dress::siding(b, s, w, &mut m);
            }
        }
    }
    dress::corner_boards(b, &mut m);
    roof::roofs(b, &mut m);
    dress::chimney(b, &mut m);
    let garden = m.pieces.len();
    yard::yard(b, grass, &mut m);

    let boxes = boxes(&m);
    let mut out = Outside::default();
    for (i, (piece, place)) in m.pieces.iter().zip(boxes).enumerate() {
        let Some((center, rotation, half)) = place else {
            continue;
        };
        // of the yard only the porch belongs to the house
        if i >= garden && (!built(piece.look) || !beside(b, center)) {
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
    out.mesh = m;
    out
}

/// The frame of the house with its outside, joined and standing. See [`outside`] for `grass`.
#[must_use]
pub fn breakable(b: &Building, detail: Detail, grass: f32) -> Breakable {
    let outside = outside(b, grass);
    let exterior: HashSet<Id> = b
        .storeys
        .iter()
        .flat_map(|s| &s.walls)
        .filter(|w| w.is_exterior())
        .map(|w| w.id)
        .collect();
    let mut frame = frame::pieces(b, detail);
    // the plain boards, windows and shingles make way for the finished ones
    frame.parts.retain(|p| {
        let outer = exterior.contains(&p.owner.wall);
        match p.kind {
            PartKind::Siding => false,
            PartKind::WindowFrame | PartKind::Glass | PartKind::DoorLeaf => !outer,
            PartKind::Trim => !outer && p.owner.storey as usize != b.storeys.len(),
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
    let first = frame.face(&outside.parts, REACH);
    hold(&mut frame, first);
    Breakable {
        frame,
        first,
        outside,
    }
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
                    rim.iter().map(move |&r| {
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
        Look::Lawn | Look::Soil | Look::Leaf | Look::Asphalt | Look::Water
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
        Look::Shingle => (Material::Shingle, paint),
        Look::Siding => (Material::Siding, paint),
        Look::Glass | Look::Mirror => (Material::Glass, BARE),
        Look::Osb => (Material::Osb, BARE),
        Look::Varnish => (Material::Oak, paint),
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
