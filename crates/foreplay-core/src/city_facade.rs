// SPDX-License-Identifier: MPL-2.0
//! Original rectangular frontage compiler, in metres. Strategy reference:
//! separate building levels, facade modules and limited prop anchors in
//! City Sample Content/Building/HDA/Bldg/BDF. See procedural-evidence.md.
//! No source building, dimensions, rule strings or transforms are consumed.
//! The street edge determines orientation regardless of polygon winding.
//! Reserve 1.35 m of clearance outside the lot for optional projections.

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Style {
    Harbor,
    ArtDeco,
    Glass,
    Brick,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detail {
    Near,
    Middle,
    Far,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Kind {
    Wall,
    Window,
    Door,
    Frame,
    Trim,
    Awning,
    Balcony,
    Rail,
    Roof,
    Parapet,
    Vent,
    Sign,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Part {
    pub id: u64,
    pub kind: Kind,
    /// World space [x,y,z]. The street threshold is at y=0.
    pub center: [f32; 3],
    /// Full width, height and depth in local axes.
    pub size: [f32; 3],
    /// Right-handed rotation about Y in radians. Local +Z points outwards.
    pub yaw: f32,
    /// Packed sRGB 0xRRGGBB.
    pub color: u32,
    /// Ground floor is zero. Roof accessories belong to the highest floor.
    pub floor: u16,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Facade {
    pub parts: Vec<Part>,
    /// Maximum top of any emitted part.
    pub height: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FacadeError {
    InvalidFootprint,
    InvalidFloors,
}

impl fmt::Display for FacadeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidFootprint => {
                "expected four finite rectangular corners, 4–250 m sides, and a valid street edge"
            }
            Self::InvalidFloors => "expected 1–80 floors",
        })
    }
}

impl std::error::Error for FacadeError {}

// A permutation of the semantic address, independent of traversal order and LOD.
fn mix(mut n: u64) -> u64 {
    n = (n ^ (n >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    n = (n ^ (n >> 27)).wrapping_mul(0x94d049bb133111eb);
    n ^ (n >> 31)
}

fn unit(n: u64) -> f32 {
    (mix(n) >> 40) as f32 / 16_777_216.
}

struct Frame {
    center: [f32; 2],
    out: [f32; 2],
    width: f32,
    depth: f32,
}

impl Frame {
    fn street(points: &[[f32; 2]], street: usize) -> Result<Self, FacadeError> {
        let bad = FacadeError::InvalidFootprint;
        if points.len() != 4 || street >= 4 || points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(bad);
        }
        let [a, b, c, d] = std::array::from_fn(|i| points[(street + i) % 4]);
        let edge = [b[0] - a[0], b[1] - a[1]];
        let rise = [a[0] - d[0], a[1] - d[1]];
        let width = edge[0].hypot(edge[1]);
        let depth = rise[0].hypot(rise[1]);
        if !(4.0..=250.).contains(&width)
            || !(4.0..=250.).contains(&depth)
            || (0..2).any(|i| (b[i] - c[i] - rise[i]).abs() > 0.002)
            || (edge[0] * rise[0] + edge[1] * rise[1]).abs() > width * 0.002
        {
            return Err(bad);
        }
        Ok(Self {
            center: [(a[0] + c[0]) * 0.5, (a[1] + c[1]) * 0.5],
            out: [rise[0] / depth, rise[1] / depth],
            width,
            depth,
        })
    }
    fn side(&self, edge: u8) -> Self {
        let [x, z] = self.out;
        let out = match edge {
            0 => [x, z],
            1 => [z, -x],
            2 => [-x, -z],
            _ => [-z, x],
        };
        let (width, depth) = if edge.is_multiple_of(2) {
            (self.width, self.depth)
        } else {
            (self.depth, self.width)
        };
        Self {
            center: self.center,
            out,
            width,
            depth,
        }
    }
}

struct Palette {
    wall: u32,
    accent: u32,
    trim: u32,
    glass: u32,
    bay: f32,
    balcony: f32,
}

impl Style {
    fn palette(self, seed: u64) -> Palette {
        let (walls, accents, trim, glass, bay, balcony) = match self {
            Self::Harbor => (
                [0xe4d3af, 0xc9d4ce, 0xdcab7d],
                [0x36786e, 0xa25439, 0x386583],
                0xf4e5c8,
                0x45626b,
                3.3,
                0.38,
            ),
            Self::ArtDeco => (
                [0xe3d0ae, 0xc6beb0, 0xb7c4ba],
                [0xab8042, 0x3f6d68, 0x4e565b],
                0xf2dfb1,
                0x3f5056,
                2.45,
                0.1,
            ),
            Self::Glass => (
                [0x586879, 0x485861, 0x67797d],
                [0x99a9af, 0x8d8d87, 0x749894],
                0xc8ced1,
                0x51798c,
                2.75,
                0.05,
            ),
            Self::Brick => (
                [0xa05d46, 0x894f40, 0xad7559],
                [0x425b51, 0x894833, 0x404957],
                0xdac6a2,
                0x3c4f5c,
                3.,
                0.2,
            ),
        };
        Palette {
            wall: walls[(seed % 3) as usize],
            accent: accents[((seed / 3) % 3) as usize],
            trim,
            glass,
            bay,
            balcony,
        }
    }
}

struct Builder {
    lot: u64,
    seed: u64,
    style: Style,
    paint: Palette,
    detail: Detail,
    facade: Facade,
}

impl Builder {
    fn face(&mut self, frame: &Frame, edge: u8, floor: u16, base: f32, height: f32) {
        let p = &self.paint;
        let ground = floor == 0;
        let street = edge == 0;
        let near = self.detail == Detail::Near;
        let width = frame.width;
        let depth = frame.depth * 0.5;
        let address = (u64::from(floor) << 40) | (u64::from(edge) << 32);
        let [nx, nz] = frame.out;
        let yaw = nx.atan2(nz);
        let lot = self.lot;
        let facade = &mut self.facade;
        let mut insert =
            |slot: u32, kind: Kind, [x, y, z]: [f32; 3], size: [f32; 3], color: u32| {
                let center = [
                    frame.center[0] + nz * x + nx * z,
                    base + y,
                    frame.center[1] - nx * x + nz * z,
                ];
                facade.height = facade.height.max(center[1] + 0.5 * size[1]);
                facade.parts.push(Part {
                    id: mix(lot ^ (address | u64::from(slot))),
                    kind,
                    center,
                    size,
                    yaw,
                    color,
                    floor,
                });
            };
        if edge == 0 {
            insert(
                0,
                Kind::Wall,
                [0., height * 0.5, 0.],
                [width, height, frame.depth],
                p.wall,
            );
        }
        if self.detail == Detail::Far {
            return;
        }
        if !near && !ground {
            insert(
                1,
                Kind::Window,
                [0., height * 0.53, depth],
                [width - 0.68, height * 0.53, 0.07],
                p.glass,
            );
            return;
        }
        insert(
            2,
            Kind::Trim,
            [0., height - 0.11, depth],
            [width + 0.24, 0.21, 0.25],
            p.trim,
        );
        // Fit whole bays only. Residual strips become symmetric corner pilasters.
        let pitch = p.bay;
        let layout = crate::facade_grammar::regular(width, 0.3, pitch)
            .expect("validated rectangle and bounded style pitch");
        let bays = layout.bays.len() as u16;
        let margin = 0.3 + layout.residual * 0.5;
        let door = bays / 2;
        for (j, sign) in [-1., 1.].into_iter().enumerate() {
            insert(
                3 + j as u32,
                Kind::Frame,
                [sign * (width - margin) * 0.5, 0.5 * height, depth],
                [margin - 0.04, height, 0.19],
                if self.style == Style::Glass {
                    p.accent
                } else {
                    p.trim
                },
            );
        }
        let mut balcony_count = 0;
        for (bay, module) in (0..bays).zip(layout.bays) {
            let slot = 32 + u32::from(bay) * 16;
            let key = self.seed ^ address ^ u64::from(slot);
            let x = module.offset - 0.5 * width;
            if ground && street && bay == door {
                let w = (pitch * 0.83).min(2.25);
                insert(
                    slot,
                    Kind::Door,
                    [x, 1.36, depth],
                    [w, 2.72, 0.19],
                    p.accent,
                );
                insert(
                    slot + 1,
                    Kind::Window,
                    [x, 1.62, depth + 0.098],
                    [w * 0.84, 1.77, 0.03],
                    p.glass,
                );
                insert(
                    slot + 2,
                    Kind::Frame,
                    [x, 1.36, depth + 0.125],
                    [0.065, 2.72, 0.06],
                    p.trim,
                );
                insert(
                    slot + 3,
                    Kind::Awning,
                    [x, 2.88, depth + 0.58],
                    [w + 0.3, 0.16, 1.24],
                    p.accent,
                );
                insert(
                    slot + 4,
                    Kind::Sign,
                    [x, 3.38, depth + 0.09],
                    [w, 0.44, 0.2],
                    p.trim,
                );
                continue;
            }
            let glass = self.style == Style::Glass;
            let w = pitch * if glass || ground { 0.91 } else { 0.67 };
            let h = height * if glass { 0.82 } else { 0.61 };
            let y = height * 0.5;
            let pane = if !glass && unit(key) < 0.13 {
                0xcaab74
            } else {
                p.glass
            };
            insert(slot, Kind::Window, [x, y, depth], [w, h, 0.085], pane);
            if !near {
                continue;
            }
            insert(
                slot + 1,
                Kind::Frame,
                [x, y, depth + 0.05],
                [0.065, h, 0.055],
                p.trim,
            );
            insert(
                slot + 2,
                Kind::Trim,
                [x, y - h * 0.5, depth + 0.08],
                [w + 0.17, 0.105, 0.225],
                p.trim,
            );
            if self.style == Style::ArtDeco || glass {
                insert(
                    slot + 3,
                    Kind::Frame,
                    [x - pitch * 0.5, 0.5 * height, depth],
                    [0.135, height, 0.23],
                    p.accent,
                );
            }
            if ground && street && !glass {
                insert(
                    slot + 4,
                    Kind::Awning,
                    [x, 3.33, depth + 0.37],
                    [w, 0.22, 0.82],
                    p.accent,
                );
            } else if !ground && balcony_count < bays.div_ceil(3) && unit(key ^ 17) < p.balcony {
                balcony_count += 1;
                insert(
                    slot + 5,
                    Kind::Balcony,
                    [x, 0.08, depth + 0.53],
                    [w + 0.28, 0.16, 1.16],
                    p.trim,
                );
                insert(
                    slot + 6,
                    Kind::Rail,
                    [x, 1.08, depth + 1.04],
                    [w + 0.25, 0.08, 0.09],
                    p.accent,
                );
                for (j, side) in [-1., 1.].into_iter().enumerate() {
                    let bx = x + side * (w * 0.5 + 0.075);
                    insert(
                        slot + 7 + j as u32,
                        Kind::Rail,
                        [bx, 0.61, depth + 1.04],
                        [0.075, 0.96, 0.075],
                        p.accent,
                    );
                    insert(
                        slot + 9 + j as u32,
                        Kind::Rail,
                        [bx, 1.08, depth + 0.53],
                        [0.075, 0.08, 1.05],
                        p.accent,
                    );
                }
            }
        }
    }
}

impl Builder {
    fn crown(&mut self, frame: &Frame, level: u16, y: f32) {
        let w = frame.width;
        let d = frame.depth;
        let [nx, nz] = frame.out;
        let yaw = nx.atan2(nz);
        let base = frame.center;
        let color = self.paint.trim;
        let mut add = |slot: u64, kind: Kind, [x, h, z]: [f32; 3], size: [f32; 3], color: u32| {
            self.facade.height = self.facade.height.max(y + h + size[1] * 0.5);
            self.facade.parts.push(Part {
                id: mix(self.lot ^ (1 << 63 | slot)),
                kind,
                center: [base[0] + nz * x + nx * z, y + h, base[1] - nx * x + nz * z],
                size,
                yaw,
                color,
                floor: level,
            });
        };
        add(
            0,
            Kind::Roof,
            [0., 0.12, 0.],
            [w + 0.28, 0.24, d + 0.28],
            color,
        );
        let cap = match self.style {
            Style::ArtDeco => 1.34,
            Style::Glass => 0.88,
            Style::Brick => 0.55,
            Style::Harbor => 0.38,
        };
        for (i, sign) in [-1., 1.].into_iter().enumerate() {
            add(
                1 + i as u64,
                Kind::Parapet,
                [0., 0.24 + cap * 0.5, sign * (d * 0.5 - 0.09)],
                [w, cap, 0.18],
                self.paint.wall,
            );
            add(
                3 + i as u64,
                Kind::Parapet,
                [sign * (w * 0.5 - 0.09), 0.24 + cap * 0.5, 0.],
                [0.18, cap, d - 0.36],
                self.paint.wall,
            );
        }
        // Lift overrun or dormer. Keep the skyline consistent at all distances.
        let tower = level >= 4;
        let h = if tower {
            2.0 + unit(self.seed ^ 71)
        } else {
            0.7 + 0.65 * unit(self.seed ^ 57)
        };
        let x = w * 0.14;
        let z = -d * 0.12;
        let span = (w * 0.34).min(6.);
        let len = (d * 0.35).min(4.);
        add(
            5,
            Kind::Vent,
            [x, 0.24 + h * 0.5, z],
            [span, h, len],
            self.paint.accent,
        );
        add(
            6,
            Kind::Roof,
            [x, 0.31 + h, z],
            [span + 0.14, 0.14, len + 0.14],
            color,
        );
        if self.detail == Detail::Near {
            for j in 0..3 {
                add(
                    7 + j,
                    Kind::Frame,
                    [x, 0.24 + h * (0.35 + 0.15 * j as f32), z + len * 0.5],
                    [span * 0.74, 0.064, 0.13],
                    0x33393d,
                );
            }
            if w > 7. && d > 7. {
                for j in 0..2 {
                    add(
                        10 + j,
                        Kind::Vent,
                        [-w * 0.29, 0.67, d * (0.12 * j as f32 - 0.2)],
                        [0.84, 0.86, 0.73],
                        0x727776,
                    );
                }
            }
        }
    }
}

/// Compile a full-detail facade. See [generate_lod] for accepted footprints.
pub fn generate(
    id: u64,
    seed: u64,
    footprint: &[[f32; 2]],
    street_edge: usize,
    floors: u16,
    style: Style,
) -> Result<Facade, FacadeError> {
    generate_lod(
        id,
        seed,
        footprint,
        street_edge,
        floors,
        style,
        Detail::Near,
    )
}

/// The footprint is a rectangle of four consecutive [x,z] corners, either winding,
/// starting anywhere. The entrance faces out from street_edge to its successor.
/// Side lengths 4..=250 m. Use a unique lot ID, with a shared district seed.
pub fn generate_lod(
    id: u64,
    seed: u64,
    footprint: &[[f32; 2]],
    street_edge: usize,
    floors: u16,
    style: Style,
    detail: Detail,
) -> Result<Facade, FacadeError> {
    if !(1..=80).contains(&floors) {
        return Err(FacadeError::InvalidFloors);
    }
    let mut frame = Frame::street(footprint, street_edge)?;
    let lot = mix(id);
    let seed = mix(lot ^ seed);
    let mut builder = Builder {
        lot,
        seed,
        style,
        paint: style.palette(seed),
        detail,
        facade: Facade {
            parts: Vec::new(),
            height: 0.,
        },
    };
    let typical = match style {
        Style::Harbor => 3.05,
        Style::Brick => 3.32,
        Style::ArtDeco => 3.54,
        Style::Glass => 3.67,
    } + 0.21 * unit(seed ^ 208);
    let at = |floor: u16| {
        if floor == 0 {
            0.
        } else {
            4.18 + typical * f32::from(floor - 1)
        }
    };
    let mut floor = 0;
    let tier1 = if floors >= 6 { floors * 2 / 3 } else { floors };
    let tier2 = if floors >= 10 && matches!(style, Style::ArtDeco | Style::Glass) {
        floors - 2
    } else {
        floors
    };
    while floor < floors {
        if floor == tier1 || floor == tier2 {
            let retreat = 0.7 + unit(seed ^ u64::from(floor)) * 1.32;
            frame.width = (frame.width - 2. * retreat).max(4.);
            frame.depth = (frame.depth - 2. * retreat).max(4.);
        }
        let next = if detail == Detail::Far {
            [tier1, tier2, floors]
                .into_iter()
                .find(|&f| f > floor)
                .unwrap_or(floors)
        } else {
            floor + 1
        };
        for edge in 0..if detail == Detail::Far { 1 } else { 4 } {
            builder.face(
                &frame.side(edge),
                edge,
                floor,
                at(floor),
                at(next) - at(floor),
            );
        }
        floor = next;
    }
    builder.crown(&frame, floors - 1, at(floors));
    Ok(builder.facade)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn seeded_lots_keep_their_skyline_and_threshold() {
        for id in 1..=120u64 {
            let (s, c) = (unit(id) * std::f32::consts::TAU).sin_cos();
            let w = 4.5 + unit(id + 13) * 29.;
            let d = 4.5 + unit(id + 74) * 21.;
            let corners =
                [[0., 0.], [w, 0.], [w, d], [0., d]].map(|[x, z]| [x * c + z * s, z * c - x * s]);
            let floors = (id % 23 + 1) as u16;
            let style =
                [Style::Harbor, Style::Brick, Style::ArtDeco, Style::Glass][id as usize % 4];
            let run = |detail| generate_lod(id, 42, &corners, 0, floors, style, detail).unwrap();
            let a = run(Detail::Near);
            assert_eq!(a, run(Detail::Near));
            let mut ids = HashSet::new();
            for p in &a.parts {
                assert!(ids.insert(p.id));
                assert!(p.size.into_iter().all(|v| v.is_finite() && v > 0.));
                assert!(p.center.into_iter().all(f32::is_finite));
                assert!(p.center[1] + p.size[1] * 0.5 <= a.height + 0.001);
            }
            let doors: Vec<_> = a.parts.iter().filter(|p| p.kind == Kind::Door).collect();
            assert_eq!(doors.len(), 1);
            let door = doors[0];
            assert!(door.yaw.sin() * (-s) + door.yaw.cos() * (-c) > 0.999);
            assert!((door.center[1] - door.size[1] * 0.5).abs() < 1e-5);
            let middle = run(Detail::Middle);
            let far = run(Detail::Far);
            assert!(far.parts.len() <= 10 && middle.parts.len() < a.parts.len());
            assert_eq!(a.height, middle.height);
            assert_eq!(a.height, far.height);
            assert!(middle.parts.contains(door));
        }
    }

    #[test]
    fn winding_and_invalid_lots() {
        let lot = [[0., 0.], [12., 0.], [12., 20.], [0., 20.]];
        let run = |points: &[[f32; 2]], edge, floors| {
            generate(23, 77, points, edge, floors, Style::Glass)
        };
        let direct = run(&lot, 0, 14).unwrap();
        assert_eq!(
            direct,
            run(&[lot[1], lot[0], lot[3], lot[2]], 0, 14).unwrap()
        );
        assert!(run(&lot, 4, 3).is_err());
        assert!(run(&lot, 1, 0).is_err());
        assert!(run(&lot[..3], 1, 1).is_err());
        for x in [9., f32::NAN, f32::INFINITY, 0.] {
            let mut bad = lot;
            bad[2][0] = x;
            assert!(run(&bad, 0, 3).is_err());
        }
        let walls = direct
            .parts
            .iter()
            .filter(|p| p.kind == Kind::Wall)
            .collect::<Vec<_>>();
        assert!(walls[0].size[0] > walls[13].size[0]);
    }
}
