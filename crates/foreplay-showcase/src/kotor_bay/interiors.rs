//! Authored interior kits for mapped Kotor thresholds. The exterior entrance
//! keeps the source feature ID. Room plans and furnishings are authored.
//! Kamelija's ground-level retail use comes from its public centre guide at
//! https://www.kamelija.me/en/shopping-center-camelija/.
//!
//! The room cells live apart from the landscape. Every portal resolves to a
//! furnished plan, and the active portal index determines the return door.

mod architecture;
mod dressing;
mod furnishings;

use crate::mesh::{Content, Mesh, Paint, mat};
use bevy_math::{Mat4, Vec2, Vec3};
use foreplay_gameplay::{Surface, WaterSample, WorldQuery};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InteriorKind {
    Home,
    Bar,
    Hotel,
    Mall,
}

impl InteriorKind {
    const ALL: [Self; 4] = [Self::Home, Self::Bar, Self::Hotel, Self::Mall];

    const fn index(self) -> usize {
        match self {
            Self::Home => 0,
            Self::Bar => 1,
            Self::Hotel => 2,
            Self::Mall => 3,
        }
    }

    const fn dimensions(self) -> Vec3 {
        match self {
            Self::Home => Vec3::new(7.8, 3.15, 13.9),
            Self::Bar => Vec3::new(10.6, 3.7, 13.5),
            Self::Hotel => Vec3::new(12.8, 4.7, 22.05),
            Self::Mall => Vec3::new(20.8, 6.4, 23.2),
        }
    }
}

/// `threshold` is the outdoor standing anchor, and `facing` points from the
/// entrance towards the street. `source_id` names the mapped exterior.
#[derive(Clone, Debug)]
pub(crate) struct InteriorPortal {
    pub source_id: u64,
    pub name: String,
    pub kind: InteriorKind,
    pub threshold: Vec3,
    pub facing: f32,
}

pub(crate) struct InteriorSet {
    portals: Vec<InteriorPortal>,
    rooms: [InteriorRoom; 4],
}

impl InteriorSet {
    pub fn new(portals: Vec<InteriorPortal>) -> Self {
        Self {
            portals,
            rooms: InteriorKind::ALL.map(build_room),
        }
    }

    pub fn append_mesh(&self, content: &mut Content) {
        for room in &self.rooms {
            if self.portals.iter().any(|portal| portal.kind == room.kind) {
                content.opaque.append(&room.mesh, Mat4::IDENTITY);
                content.glass.append(&room.glass, Mat4::IDENTITY);
            }
        }
    }

    pub fn nearest_portal(&self, at: Vec3, range: f32) -> Option<usize> {
        self.portals
            .iter()
            .enumerate()
            .filter_map(|(index, portal)| {
                let distance = portal.threshold.distance_squared(at);
                (distance <= range * range).then_some((index, distance))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(index, _)| index)
    }

    pub fn room(&self, index: usize) -> Option<&InteriorRoom> {
        self.portals
            .get(index)
            .map(|portal| &self.rooms[portal.kind.index()])
    }

    pub fn portal(&self, index: usize) -> Option<&InteriorPortal> {
        self.portals.get(index)
    }
}

#[derive(Clone, Copy)]
struct Solid {
    lo: Vec3,
    hi: Vec3,
}

impl Solid {
    fn push_out(self, point: Vec3, radius: f32, height: f32) -> Vec2 {
        if point.y + height <= self.lo.y || point.y >= self.hi.y {
            return Vec2::ZERO;
        }
        let p = Vec2::new(point.x, point.z);
        let lo = Vec2::new(self.lo.x, self.lo.z);
        let hi = Vec2::new(self.hi.x, self.hi.z);
        let delta = p - p.clamp(lo, hi);
        let distance = delta.length();
        if distance >= radius {
            return Vec2::ZERO;
        }
        if distance > 1.0e-5 {
            return delta * ((radius - distance) / distance);
        }
        [
            Vec2::new(lo.x - p.x - radius, 0.0),
            Vec2::new(hi.x - p.x + radius, 0.0),
            Vec2::new(0.0, lo.y - p.y - radius),
            Vec2::new(0.0, hi.y - p.y + radius),
        ]
        .into_iter()
        .min_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap_or(Vec2::ZERO)
    }
}

pub(crate) struct InteriorRoom {
    kind: InteriorKind,
    origin: Vec3,
    entry: Vec3,
    npc_spots: Vec<(Vec3, f32)>,
    mesh: Mesh,
    glass: Mesh,
    rugs: Vec<(Vec2, Vec2)>,
    solids: Vec<Solid>,
}

impl InteriorRoom {
    pub fn spawn(&self) -> (Vec3, f32) {
        (self.entry + Vec3::Z * 0.72, 0.0)
    }

    pub fn near_exit(&self, at: Vec3) -> bool {
        at.distance_squared(self.entry) < 1.28_f32.powi(2)
    }

    pub fn lights(&self) -> [[f32; 4]; 2] {
        let (a, aw, b, bw) = match self.kind {
            InteriorKind::Home => (
                Vec3::new(-0.4, 2.61, 3.05),
                1.55,
                Vec3::new(2.95, 1.94, 4.67),
                1.05,
            ),
            InteriorKind::Bar => (
                Vec3::new(-2.75, 2.47, 3.19),
                2.10,
                Vec3::new(2.80, 2.58, 7.30),
                2.35,
            ),
            InteriorKind::Hotel => (
                Vec3::new(0.0, 3.54, 4.65),
                2.55,
                Vec3::new(3.90, 2.72, 8.54),
                1.95,
            ),
            InteriorKind::Mall => (
                Vec3::new(-2.5, 4.84, 7.95),
                2.40,
                Vec3::new(5.10, 3.82, 14.0),
                2.30,
            ),
        };
        [
            (self.origin + a).extend(aw).to_array(),
            (self.origin + b).extend(bw).to_array(),
        ]
    }

    pub fn npc_spots(&self) -> Vec<(Vec3, f32)> {
        self.npc_spots.clone()
    }
}

impl WorldQuery for InteriorRoom {
    fn height(&self, _x: f32, _z: f32) -> f32 {
        self.origin.y
    }

    fn normal(&self, _x: f32, _z: f32) -> Vec3 {
        Vec3::Y
    }

    fn blocked(&self, at: Vec3, radius: f32) -> bool {
        self.blocked_span(at, radius, 1.75)
    }

    fn blocked_span(&self, at: Vec3, radius: f32, height: f32) -> bool {
        self.solids
            .iter()
            .any(|mark| mark.push_out(at, radius, height).length_squared() > 1.0e-8)
    }

    fn push_out(&self, at: Vec3, radius: f32) -> Vec2 {
        self.push_out_span(at, radius, 1.75)
    }

    fn push_out_span(&self, at: Vec3, radius: f32, height: f32) -> Vec2 {
        self.solids
            .iter()
            .map(|mark| mark.push_out(at, radius, height))
            .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
            .unwrap_or(Vec2::ZERO)
    }

    fn surface(&self, x: f32, z: f32) -> Surface {
        let local = Vec2::new(x - self.origin.x, z - self.origin.z);
        if self
            .rugs
            .iter()
            .any(|(lo, hi)| local.cmpge(*lo).all() && local.cmple(*hi).all())
        {
            // The existing soft-step sound is used for woven pile. Rugs are
            // flush for avatar contacts and never sink like a terrain layer.
            Surface::Grass
        } else {
            Surface::Cobble
        }
    }

    fn water(&self, _x: f32, _z: f32, _time: f32) -> Option<WaterSample> {
        None
    }
}

struct Builder {
    origin: Vec3,
    dimensions: Vec3,
    mesh: Mesh,
    glass: Mesh,
    rugs: Vec<(Vec2, Vec2)>,
    solids: Vec<Solid>,
}

fn stone(color: [f32; 3]) -> Paint {
    Paint::new(mat::DRESSED_STONE, color)
}

fn wood(color: [f32; 3]) -> Paint {
    Paint::new(mat::WOOD_PLANK, color)
}

fn metal(color: [f32; 3]) -> Paint {
    Paint::new(mat::IRON, color)
}

fn plaster(color: [f32; 3]) -> Paint {
    Paint::new(mat::PLASTER, color)
}

impl Builder {
    fn panel(&mut self, lo: Vec3, hi: Vec3, paint: Paint) {
        let position = self.origin + (lo + hi) * 0.5;
        self.mesh
            .cuboid(Mat4::from_translation(position), (hi - lo) * 0.5, &paint);
    }

    fn solid(&mut self, lo: Vec3, hi: Vec3, paint: Paint) {
        self.panel(lo, hi, paint);
        self.obstacle(lo, hi);
    }

    fn obstacle(&mut self, lo: Vec3, hi: Vec3) {
        self.solids.push(Solid {
            lo: self.origin + lo,
            hi: self.origin + hi,
        });
    }

    fn round(&mut self, base: Vec3, r0: f32, r1: f32, height: f32, sides: u32, paint: Paint) {
        self.mesh.cylinder(
            Mat4::from_translation(self.origin + base),
            r0,
            r1,
            height,
            sides,
            true,
            &paint,
        );
    }

    fn accent(&mut self, center: Vec3, color: [f32; 3], radius: f32) {
        let rim = metal([0.19, 0.15, 0.08]);
        self.round(center, radius * 0.95, radius, 0.045, 18, rim);
        self.round(
            center - Vec3::Y * 0.026,
            radius * 0.84,
            radius * 0.85,
            0.032,
            18,
            plaster(color),
        );
        self.round(
            center - Vec3::Y * 0.031,
            radius * 0.62,
            radius * 0.69,
            0.009,
            18,
            Paint::new(mat::EMISSIVE, color.map(|value| value * 1.3)),
        );
    }

    fn shell(&mut self, finish: Paint, floor: Paint, modern: bool) {
        const WALL: f32 = 0.24;
        let half_x = self.dimensions.x * 0.5;
        let end = self.dimensions.z;
        let top = self.dimensions.y;
        let left = -half_x;
        let right = half_x;
        let entry = if modern { 1.30 } else { 0.90 };
        let lintel = if modern { 2.6 } else { 2.24 };

        self.panel(
            Vec3::new(left, -0.15, 0.0),
            Vec3::new(right, 0.0, end),
            floor,
        );
        self.side_wall(-1.0, finish, &[3.35, end * 0.78], modern);
        self.side_wall(1.0, finish, &[end * 0.49], modern);
        self.solid(
            Vec3::new(left, 0.0, end - WALL),
            Vec3::new(right, top, end),
            finish,
        );
        self.solid(
            Vec3::new(left, 0.0, 0.0),
            Vec3::new(-entry, top, WALL),
            finish,
        );
        self.solid(
            Vec3::new(entry, 0.0, 0.0),
            Vec3::new(right, top, WALL),
            finish,
        );
        self.solid(
            Vec3::new(-entry, lintel, 0.0),
            Vec3::new(entry, top, WALL),
            finish,
        );
        self.panel(
            Vec3::new(left, top, 0.0),
            Vec3::new(right, top + 0.22, end),
            if modern {
                stone([0.84, 0.82, 0.76])
            } else {
                plaster([0.75, 0.71, 0.63])
            },
        );
        self.door_trim(0.0, WALL + 0.025, entry, lintel, modern);

        // The short vestibule stands beyond a clear door opening. Its return
        // wall bounds the room cell and avoids an unbounded exterior walk.
        self.panel(
            Vec3::new(-entry, -0.15, -1.3),
            Vec3::new(entry, 0.0, WALL),
            floor,
        );
        for (a, b) in [(-entry - WALL, -entry), (entry, entry + WALL)] {
            self.solid(
                Vec3::new(a, 0.0, -1.3),
                Vec3::new(b, lintel + 0.08, WALL),
                finish,
            );
        }
        self.solid(
            Vec3::new(-entry - WALL, 0.0, -1.45),
            Vec3::new(entry + WALL, lintel + 0.08, -1.3),
            finish,
        );
    }

    fn door_trim(&mut self, x: f32, z: f32, half_width: f32, height: f32, modern: bool) {
        let finish = if modern {
            metal([0.15, 0.17, 0.18])
        } else {
            stone([0.72, 0.66, 0.56])
        };
        let band = if modern { 0.068 } else { 0.13 };
        let depth = if modern { 0.042 } else { 0.072 };
        let left = x - half_width;
        let right = x + half_width;
        for (a, b) in [(left - band, left), (right, right + band)] {
            self.panel(
                Vec3::new(a, 0.0, z - depth),
                Vec3::new(b, height + band, z + depth),
                finish,
            );
        }
        self.panel(
            Vec3::new(left - band, height, z - depth),
            Vec3::new(right + band, height + band, z + depth),
            finish,
        );
    }

    fn partition(&mut self, z: f32, doors: &[(f32, f32)], finish: Paint, modern: bool) {
        let half_x = self.dimensions.x * 0.5;
        let h = self.dimensions.y;
        let lintel = if modern { 2.65 } else { 2.30 };
        let mut pos = -half_x + 0.22;
        for &(x, width) in doors {
            let open_lo = x - width * 0.5;
            let open_hi = x + width * 0.5;
            self.solid(
                Vec3::new(pos, 0.0, z - 0.12),
                Vec3::new(open_lo, h, z + 0.12),
                finish,
            );
            if modern {
                self.solid(
                    Vec3::new(open_lo, lintel, z - 0.12),
                    Vec3::new(open_hi, h, z + 0.12),
                    finish,
                );
                self.door_trim(x, z - 0.13, width * 0.5, lintel, true);
                self.door_trim(x, z + 0.13, width * 0.5, lintel, true);
            } else {
                let rise = 0.28 + width * 0.12;
                let band = 0.16;
                let cap = lintel + rise + band;
                self.solid(
                    Vec3::new(open_lo, cap, z - 0.12),
                    Vec3::new(open_hi, h, z + 0.12),
                    finish,
                );
                let slices = 15;
                let arch_y = |u: f32| lintel + (rise + band * 0.70) * (1.0 - u * u).max(0.0).sqrt();
                for i in 0..slices {
                    let u0 = i as f32 * 2.0 / slices as f32 - 1.0;
                    let u1 = (i + 1) as f32 * 2.0 / slices as f32 - 1.0;
                    let x0 = x + u0 * width * 0.5;
                    let x1 = x + u1 * width * 0.5;
                    let y0 = arch_y(u0);
                    let y1 = arch_y(u1);
                    self.stone_block(
                        [
                            Vec2::new(x0, y0),
                            Vec2::new(x1, y1),
                            Vec2::new(x1, cap),
                            Vec2::new(x0, cap),
                        ],
                        z - 0.12,
                        z + 0.12,
                        finish,
                    );
                    self.obstacle(
                        Vec3::new(x0, y0.min(y1), z - 0.12),
                        Vec3::new(x1, cap, z + 0.12),
                    );
                }
                self.arch(x, z, width * 0.5, lintel, rise, band);
            }
            pos = open_hi;
        }
        self.solid(
            Vec3::new(pos, 0.0, z - 0.12),
            Vec3::new(half_x - 0.22, h, z + 0.12),
            finish,
        );
    }
}

fn build_room(kind: InteriorKind) -> InteriorRoom {
    let origin = Vec3::new(12_000.0 + kind.index() as f32 * 48.0, 2.0, -12_000.0);
    let dimensions = kind.dimensions();
    let mut builder = Builder {
        origin,
        dimensions,
        mesh: Mesh::new(),
        glass: Mesh::new(),
        rugs: Vec::new(),
        solids: Vec::new(),
    };
    let clear_spots = match kind {
        InteriorKind::Home => furnishings::house(&mut builder),
        InteriorKind::Bar => furnishings::bar(&mut builder),
        InteriorKind::Hotel => furnishings::hotel(&mut builder),
        InteriorKind::Mall => furnishings::mall(&mut builder),
    };
    let mut room = InteriorRoom {
        kind,
        origin,
        entry: origin + Vec3::Z * 0.46,
        npc_spots: Vec::with_capacity(clear_spots.len()),
        mesh: builder.mesh,
        glass: builder.glass,
        rugs: builder.rugs,
        solids: builder.solids,
    };
    room.npc_spots = clear_spots
        .into_iter()
        .filter_map(|(local, yaw)| {
            let point = origin + Vec3::new(local.x, 0.0, local.y);
            (!room.blocked(point, 0.38)).then_some((point, yaw))
        })
        .collect();
    room
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_room_kits_clear_entry_and_adjoining_rooms() {
        for kind in InteriorKind::ALL {
            let room = build_room(kind);
            let (spawn, yaw) = room.spawn();
            assert_eq!(yaw, 0.0);
            assert!(room.near_exit(spawn));
            assert!(!room.blocked(spawn, 0.35));
            assert!(room.mesh.triangle_count() > 1_000);
            assert!(room.npc_spots().len() >= 2, "{kind:?}");
            assert!(room.blocked(room.origin + Vec3::Z * -1.25, 0.35));
            let partition = match kind {
                InteriorKind::Home => Vec3::new(0.0, 0.0, 5.8),
                InteriorKind::Bar => Vec3::new(0.0, 0.0, 9.4),
                InteriorKind::Hotel => Vec3::new(0.0, 0.0, 9.9),
                InteriorKind::Mall => Vec3::new(-4.9, 0.0, 15.1),
            };
            for delta in [-0.65, 0.0, 0.65] {
                assert!(!room.blocked(room.origin + partition + Vec3::Z * delta, 0.35));
            }
            let extension = match kind {
                InteriorKind::Home => Some(Vec3::new(-0.58, 0.0, 10.18)),
                InteriorKind::Hotel => Some(Vec3::new(0.0, 0.0, 16.18)),
                InteriorKind::Bar | InteriorKind::Mall => None,
            };
            if let Some(extension) = extension {
                for delta in [-0.6, 0.0, 0.6] {
                    let p = room.origin + extension + Vec3::Z * delta;
                    assert!(!room.blocked(p, 0.35), "{kind:?} bedroom approach at {p:?}");
                }
            }
            for (lo, hi) in &room.rugs {
                let center = (lo + hi) * 0.5;
                assert_eq!(
                    room.surface(room.origin.x + center.x, room.origin.z + center.y),
                    Surface::Grass,
                );
            }
        }
    }

    #[test]
    fn same_room_kind_keeps_each_mapped_return_threshold() {
        let entrances = [
            InteriorPortal {
                source_id: 1,
                name: "Property A".to_owned(),
                kind: InteriorKind::Home,
                threshold: Vec3::ZERO,
                facing: 1.25,
            },
            InteriorPortal {
                source_id: 2,
                name: "Property B".to_owned(),
                kind: InteriorKind::Home,
                threshold: Vec3::X * 5.0,
                facing: -0.25,
            },
        ];
        let set = InteriorSet::new(Vec::from(entrances));
        assert_eq!(set.nearest_portal(Vec3::X * 5.2, 1.3), Some(1));
        assert_eq!(set.nearest_portal(Vec3::X * 10.0, 1.3), None);
        assert_eq!(set.portal(1).unwrap().source_id, 2);
        assert_eq!(set.room(0).unwrap().spawn(), set.room(1).unwrap().spawn());
        assert_ne!(
            set.portal(0).unwrap().threshold,
            set.portal(1).unwrap().threshold
        );
    }
}
