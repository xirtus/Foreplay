//! Footprint-preserving building construction for the playable waterfront.
//! Detail follows the historic masonry and joinery of the Bay of Kotor,
//! with roof plans and finish families authored where surveys are unavailable.

use super::{area, triangle};
use crate::kotor_bay::geo::{at, bounds, point_inside};
use crate::mesh::{Mesh, Paint, Rng, mat, wall_paint};
use crate::rooftile::RoofFace;
use crate::townlife::{Anchor, Kind};
use bevy_math::{Mat4, Quat, Vec2, Vec3};

const IRON: Paint = Paint::new(mat::IRON, [0.10, 0.12, 0.11]);
const LIMESTONE: Paint = Paint::new(mat::DRESSED_STONE, [0.78, 0.74, 0.64]);
const WINDOW: Paint = Paint::new(mat::GLASS_DARK, [0.19, 0.28, 0.34]);

pub(super) struct BuildingShell<'a> {
    pub id: u64,
    pub pts: &'a [Vec2],
    pub base: f32,
    pub bottom: f32,
    pub top: f32,
    pub floors: usize,
    pub front: Option<usize>,
    pub entrance_grade: Option<f32>,
    pub detailed_tiles: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Finish {
    Rusticated,
    Limewash,
    Villa,
    Fisher,
    Merchant,
}

struct Style {
    finish: Finish,
    wall: Paint,
    base_stone: Paint,
    shutter: Paint,
    joinery: Paint,
    roof: [f32; 3],
}

fn style(shell: &BuildingShell, rng: &mut Rng) -> Style {
    use Finish::*;
    let finish = *rng.pick(&[Rusticated, Limewash, Villa, Fisher, Merchant, Rusticated]);
    let (material, color, shutter, wood, roof) = match finish {
        Rusticated => (
            mat::ASHLAR,
            [0.72, 0.69, 0.59],
            [0.10, 0.22, 0.18],
            [0.30, 0.19, 0.10],
            [0.73, 0.52, 0.43],
        ),
        Limewash => (
            mat::PLASTER,
            [0.83, 0.78, 0.65],
            [0.66, 0.69, 0.63],
            [0.34, 0.24, 0.14],
            [0.92, 0.68, 0.55],
        ),
        Villa => (
            mat::PLASTER,
            [0.80, 0.70, 0.53],
            [0.22, 0.29, 0.28],
            [0.27, 0.21, 0.15],
            [0.82, 0.59, 0.47],
        ),
        Fisher => (
            mat::ASHLAR,
            [0.61, 0.60, 0.54],
            [0.41, 0.38, 0.31],
            [0.26, 0.17, 0.09],
            [0.74, 0.53, 0.43],
        ),
        Merchant => (
            mat::PLASTER,
            [0.76, 0.72, 0.63],
            [0.27, 0.18, 0.13],
            [0.25, 0.19, 0.13],
            [0.65, 0.52, 0.45],
        ),
    };
    let tint = rng.range(0.82, 1.17);
    let wall = wall_paint(
        Paint::new(material, color.map(|x: f32| (x * tint).min(0.97))),
        shell.base,
        shell.top,
    );
    Style {
        finish,
        wall,
        base_stone: wall_paint(
            Paint::new(mat::KOTOR_LIMESTONE, [0.68, 0.66, 0.56]),
            shell.base,
            shell.base + 0.52,
        ),
        shutter: Paint::new(mat::LOUVRE, shutter),
        joinery: Paint::new(mat::WOOD_PLANK, wood),
        roof,
    }
}

#[derive(Clone, Copy)]
struct Wall {
    origin: Vec2,
    along: Vec2,
    out: Vec2,
}

impl Wall {
    fn between(a: Vec2, b: Vec2) -> Self {
        let along = (b - a).normalize_or(Vec2::X);
        Self {
            origin: a,
            along,
            out: Vec2::new(along.y, -along.x),
        }
    }

    fn point(self, x: f32, y: f32, z: f32) -> Vec3 {
        at(self.origin + self.along * x + self.out * z, y)
    }

    /// Continuous UV coordinates along the wall keep mortar seams aligned
    /// across the pieces surrounding an opening.
    fn panel(self, m: &mut Mesh, x: [f32; 2], y: [f32; 2], z: f32, paint: Paint) {
        if x[1] - x[0] < 0.002 || y[1] - y[0] < 0.002 {
            return;
        }
        let p = [
            self.point(x[1], y[0], z),
            self.point(x[0], y[0], z),
            self.point(x[0], y[1], z),
            self.point(x[1], y[1], z),
        ];
        m.quad(
            p,
            [
                Vec2::new(x[1], y[0]),
                Vec2::new(x[0], y[0]),
                Vec2::new(x[0], y[1]),
                Vec2::new(x[1], y[1]),
            ],
            &paint,
        );
    }

    fn slab(self, m: &mut Mesh, x: [f32; 2], y: [f32; 2], z: [f32; 2], bevel: f32, paint: Paint) {
        let b = bevel.min((y[1] - y[0]) * 0.4).min((x[1] - x[0]) * 0.2);
        let outline = [
            (x[0] + b, y[0]),
            (x[1] - b, y[0]),
            (x[1], y[0] + b),
            (x[1], y[1] - b),
            (x[1] - b, y[1]),
            (x[0] + b, y[1]),
            (x[0], y[1] - b),
            (x[0], y[0] + b),
        ];
        let mid = self.point((x[0] + x[1]) * 0.5, (y[0] + y[1]) * 0.5, z[1]);
        for i in 0..outline.len() {
            let (x0, y0) = outline[i];
            let (x1, y1) = outline[(i + 1) % outline.len()];
            let q0 = self.point(x0, y0, z[1]);
            let q1 = self.point(x1, y1, z[1]);
            triangle(m, [mid, q1, q0], paint);
            m.quad_metric(
                [q0, q1, self.point(x1, y1, z[0]), self.point(x0, y0, z[0])],
                &paint,
            );
        }
    }

    fn reveal(self, m: &mut Mesh, x: [f32; 2], y: [f32; 2], depth: f32, paint: Paint) {
        let inset = [
            self.point(x[0], y[0], -depth),
            self.point(x[1], y[0], -depth),
            self.point(x[1], y[1], -depth),
            self.point(x[0], y[1], -depth),
        ];
        let face = [
            self.point(x[0], y[0], 0.015),
            self.point(x[1], y[0], 0.015),
            self.point(x[1], y[1], 0.015),
            self.point(x[0], y[1], 0.015),
        ];
        for i in 0..4 {
            let j = (i + 1) % 4;
            m.quad_metric([face[j], face[i], inset[i], inset[j]], &paint);
        }
    }
}

#[derive(Clone, Copy)]
struct Opening {
    x: [f32; 2],
    y: [f32; 2],
    door: bool,
}

fn punch_course(
    m: &mut Mesh,
    wall: Wall,
    length: f32,
    course: [f32; 2],
    openings: &[Opening],
    paint: Paint,
) {
    let mut left = 0.0;
    for op in openings {
        wall.panel(m, [left, op.x[0]], course, 0.0, paint);
        wall.panel(m, op.x, [course[0], op.y[0]], 0.0, paint);
        wall.panel(m, op.x, [op.y[1], course[1]], 0.0, paint);
        left = op.x[1];
    }
    wall.panel(m, [left, length], course, 0.0, paint);
}

fn window(m: &mut Mesh, wall: Wall, op: Opening, style: &Style, rng: &mut Rng, full: bool) {
    let [left, right] = op.x;
    let [sill, head] = op.y;
    let depth = if full { 0.19 } else { 0.12 };
    let cs = LIMESTONE.ao(0.84);
    let frame = Paint::new(mat::WOOD_PAINT, [0.21, 0.17, 0.11]);
    wall.reveal(m, op.x, op.y, depth, cs.ao(0.66));
    wall.panel(m, op.x, op.y, -depth + 0.006, WINDOW.ao(0.62));
    let cx = (left + right) * 0.5;
    for x in [
        [left, left + 0.045],
        [cx - 0.019, cx + 0.019],
        [right - 0.045, right],
    ] {
        wall.panel(m, x, op.y, -depth + 0.014, frame);
    }
    let middle = (sill + head) * 0.5;
    for y in [
        [sill, sill + 0.052],
        [middle - 0.024, middle + 0.024],
        [head - 0.048, head],
    ] {
        wall.panel(m, op.x, y, -depth + 0.015, frame);
    }
    if full {
        wall.slab(
            m,
            [left - 0.14, right + 0.14],
            [sill - 0.13, sill + 0.012],
            [-0.03, 0.20],
            0.028,
            cs,
        );
        wall.slab(
            m,
            [left - 0.11, right + 0.11],
            [head, head + 0.118],
            [-0.015, 0.055],
            0.02,
            cs,
        );
    } else {
        let [a, b] = [left - 0.12, right + 0.12];
        let [c, d] = [sill - 0.08, sill + 0.01];
        wall.panel(m, [a, b], [c, d], 0.10, cs);
        wall.panel(
            m,
            [left - 0.09, right + 0.09],
            [head, head + 0.105],
            0.032,
            cs,
        );
        m.quad_metric(
            [
                wall.point(a, d, 0.0),
                wall.point(a, d, 0.10),
                wall.point(b, d, 0.10),
                wall.point(b, d, 0.0),
            ],
            &cs,
        );
    }
    for x in [[left - 0.08, left], [right, right + 0.08]] {
        wall.panel(m, x, op.y, 0.021, cs);
    }
    if rng.f() < 0.18 {
        return;
    }
    let width = (right - left) * 0.42;
    for (hinge, sgn) in [(left, -1.0), (right, 1.0)] {
        let pivot = wall.point(hinge, sill + 0.04, 0.051);
        let yaw = rng.range(0.16, 0.66);
        let leaf = Wall::between(
            Vec2::new(pivot.x, pivot.z),
            Vec2::new(pivot.x, pivot.z) + wall.along * (yaw.cos() * sgn) + wall.out * yaw.sin(),
        );
        let outer = if sgn < 0.0 { leaf.out } else { -leaf.out };
        let panel = Wall { out: outer, ..leaf };
        // Pivoted leaves have two finished faces so the louvres cast their
        // own broken silhouette when the car passes under the window.
        for z in [0.0, 0.034] {
            let p = panel;
            let corners = [
                p.point(0.0, sill + 0.04, z),
                p.point(width, sill + 0.04, z),
                p.point(width, head - 0.02, z),
                p.point(0.0, head - 0.02, z),
            ];
            let ordered = if z > 0.0 {
                [corners[1], corners[0], corners[3], corners[2]]
            } else {
                corners
            };
            m.quad_metric(ordered, &style.shutter);
        }
        if full {
            for y in [sill + 0.09, head - 0.095] {
                panel.slab(
                    m,
                    [0.0, width],
                    [y - 0.026, y + 0.026],
                    [0.026, 0.061],
                    0.01,
                    style.shutter,
                );
            }
            let span = head - sill - 0.22;
            let count = (span / 0.108).max(1.0).round() as usize;
            for n in 0..count {
                let y = sill + 0.13 + (n as f32 + 0.5) * span / count as f32;
                let slats = [
                    panel.point(0.037, y - 0.015, 0.038),
                    panel.point(width - 0.03, y - 0.015, 0.038),
                    panel.point(width - 0.03, y + 0.023, 0.063),
                    panel.point(0.037, y + 0.023, 0.063),
                ];
                m.quad_metric(slats, &style.shutter);
            }
        }
    }
}

fn door(m: &mut Mesh, wall: Wall, op: Opening, style: &Style, full: bool) {
    let [a, b] = op.x;
    let [sill, head] = op.y;
    let mid = (a + b) * 0.5;
    let depth = 0.14;
    wall.reveal(m, op.x, op.y, depth, LIMESTONE.ao(0.64));
    wall.panel(m, op.x, op.y, -depth, style.joinery.ao(0.73));
    for x in [[a - 0.11, a + 0.028], [b - 0.028, b + 0.11]] {
        wall.slab(m, x, [sill - 0.024, head], [-0.08, 0.044], 0.023, LIMESTONE);
    }
    wall.slab(
        m,
        [a - 0.14, b + 0.14],
        [head, head + 0.14],
        [-0.02, 0.083],
        0.03,
        LIMESTONE,
    );
    wall.slab(
        m,
        [a - 0.14, b + 0.14],
        [sill - 0.11, sill + 0.018],
        [-0.04, 0.29],
        0.026,
        LIMESTONE,
    );
    if full {
        let frame = Paint::new(mat::WOOD_PAINT, [0.22, 0.15, 0.09]);
        for cx in [mid - 0.24, mid + 0.24] {
            for y in [sill + 0.29, sill + 1.12] {
                wall.slab(
                    m,
                    [cx - 0.16, cx + 0.16],
                    [y, y + 0.60],
                    [-0.141, -0.117],
                    0.035,
                    frame,
                );
            }
        }
        wall.slab(
            m,
            [mid + 0.065, mid + 0.105],
            [sill + 0.94, sill + 1.04],
            [-0.128, -0.088],
            0.009,
            IRON,
        );
        window_lantern(m, wall, b + 0.34, sill + 1.90);
    }
}

fn window_lantern(m: &mut Mesh, wall: Wall, x: f32, y: f32) {
    let mount = wall.point(x, y, 0.035);
    let bulb = wall.point(x, y + 0.03, 0.21);
    let shade = Paint::new(mat::EMISSIVE, [0.76, 0.45, 0.19]);
    m.cuboid(
        Mat4::from_translation(mount),
        Vec3::new(0.043, 0.10, 0.043),
        &IRON,
    );
    m.cylinder(
        Mat4::from_translation(bulb),
        0.058,
        0.092,
        0.17,
        6,
        true,
        &shade,
    );
    m.cylinder(
        Mat4::from_translation(bulb + Vec3::Y * 0.17),
        0.12,
        0.042,
        0.075,
        7,
        true,
        &IRON,
    );
}

fn balcony(m: &mut Mesh, wall: Wall, x: [f32; 2], y: f32) {
    let depth = 0.52;
    wall.slab(m, x, [y - 0.16, y - 0.01], [-0.04, depth], 0.028, LIMESTONE);
    for px in [x[0] + 0.17, x[1] - 0.17] {
        wall.slab(
            m,
            [px - 0.055, px + 0.055],
            [y - 0.41, y - 0.06],
            [-0.04, 0.29],
            0.028,
            LIMESTONE.ao(0.82),
        );
    }
    let n = (((x[1] - x[0]) / 0.106).round() as usize).max(2);
    for i in 0..=n {
        let px = x[0] + i as f32 / n as f32 * (x[1] - x[0]);
        let support = if i == 0 || i == n { 0.024 } else { 0.008 };
        let base = wall.point(px, y, depth - 0.03);
        m.cylinder(
            Mat4::from_translation(base),
            support,
            support,
            0.84,
            4,
            false,
            &IRON,
        );
    }
    wall.slab(
        m,
        [x[0] - 0.017, x[1] + 0.017],
        [y + 0.83, y + 0.87],
        [depth - 0.071, depth + 0.01],
        0.009,
        IRON,
    );
    for px in x {
        wall.slab(
            m,
            [px - 0.022, px + 0.022],
            [y + 0.83, y + 0.87],
            [0.02, depth],
            0.007,
            IRON,
        );
    }
}

fn gutter(mesh: &mut Mesh, wall: Wall, length: f32, low: f32, high: f32, left: bool) {
    let zinc = Paint::new(mat::METAL, [0.43, 0.44, 0.40]).ao(0.92);
    let pipe = |mesh: &mut Mesh, a: Vec3, b: Vec3, radius: f32| {
        let axis = b - a;
        mesh.cylinder(
            Mat4::from_rotation_translation(
                Quat::from_rotation_arc(Vec3::Y, axis.normalize_or(Vec3::Y)),
                a,
            ),
            radius,
            radius,
            axis.length(),
            8,
            false,
            &zinc,
        );
    };
    let x = if left { 0.23 } else { length - 0.23 };
    let eave = high - 0.10;
    pipe(
        mesh,
        wall.point(0.04, eave, 0.235),
        wall.point(length - 0.04, eave, 0.235),
        0.069,
    );
    let inner = wall.point(x, eave - 0.25, 0.098);
    let bottom = wall.point(x, low + 0.21, 0.098);
    pipe(mesh, wall.point(x, eave - 0.036, 0.236), inner, 0.041);
    pipe(mesh, bottom, inner, 0.041);
    pipe(mesh, bottom, wall.point(x, low + 0.10, 0.24), 0.044);
    for y in [low + 0.36, (low + high) * 0.5, high - 0.60] {
        wall.slab(
            mesh,
            [x - 0.053, x + 0.053],
            [y, y + 0.034],
            [0.021, 0.144],
            0.007,
            zinc,
        );
    }
}

pub(super) fn build(
    mesh: &mut Mesh,
    anchors: &mut Vec<Anchor>,
    roof_faces: &mut Vec<RoofFace>,
    shell: BuildingShell<'_>,
) {
    let mut rng = Rng::new(shell.id);
    let spec = style(&shell, &mut rng);
    let floor_height = (shell.top - shell.base) / shell.floors as f32;
    for (i, (a, b)) in shell
        .pts
        .iter()
        .copied()
        .zip(shell.pts.iter().copied().cycle().skip(1))
        .enumerate()
    {
        let length = a.distance(b);
        if length < 0.16 {
            continue;
        }
        let wall = Wall::between(a, b);
        let front = shell.front == Some(i);
        let full = front && shell.detailed_tiles;
        let courses = if front {
            (length / 2.6).round()
        } else {
            (length / 3.4).round()
        }
        .clamp(1.0, 10.0) as usize;
        let plinth = if spec.finish == Finish::Fisher {
            0.29
        } else {
            0.52
        };
        wall.panel(
            mesh,
            [0.0, length],
            [shell.bottom, shell.base - 0.018],
            0.026,
            spec.base_stone,
        );
        for floor in 0..shell.floors {
            let start = shell.base + floor as f32 * floor_height;
            let end = start + floor_height;
            let mut openings = Vec::new();
            let has_door = front && floor == 0 && length > 1.9 && floor_height >= 2.30;
            if length > 1.60 {
                for n in 0..courses {
                    let cx = (n as f32 + 0.5) / courses as f32 * length;
                    // Place the primary door at the exact mapped facade midpoint.
                    if has_door && (cx - length * 0.5).abs() < 1.12 {
                        continue;
                    }
                    let width = if spec.finish == Finish::Villa {
                        0.59
                    } else {
                        0.44
                    } * rng.range(0.82, 1.09);
                    let sill = start + floor_height * if floor == 0 { 0.36 } else { 0.30 };
                    openings.push(Opening {
                        x: [cx - width, cx + width],
                        y: [sill, end - floor_height * 0.15],
                        door: false,
                    });
                }
            }
            if has_door {
                let sill = shell
                    .entrance_grade
                    .unwrap_or(shell.base)
                    .clamp(start, end - 2.15);
                openings.push(Opening {
                    x: [length * 0.5 - 0.49, length * 0.5 + 0.49],
                    y: [sill, (sill + 2.18).min(end - 0.105)],
                    door: true,
                });
            }
            openings.sort_by(|a, b| a.x[0].total_cmp(&b.x[0]));
            punch_course(mesh, wall, length, [start, end], &openings, spec.wall);
            if floor == 0 {
                punch_course(
                    mesh,
                    Wall {
                        origin: wall.origin + wall.out * 0.014,
                        ..wall
                    },
                    length,
                    [start, start + plinth],
                    &openings
                        .iter()
                        .copied()
                        .filter(|o| o.door)
                        .map(|mut o| {
                            o.y[0] = o.y[0].min(start + plinth);
                            o.y[1] = o.y[1].min(start + plinth);
                            o
                        })
                        .collect::<Vec<_>>(),
                    spec.base_stone,
                );
            }
            for (opening_id, op) in openings.iter().copied().enumerate() {
                if op.door {
                    door(mesh, wall, op, &spec, full);
                } else {
                    window(mesh, wall, op, &spec, &mut rng, full);
                    if front
                        && floor == 1
                        && courses > 1
                        && opening_id == courses / 2
                        && matches!(spec.finish, Finish::Merchant | Finish::Villa)
                    {
                        balcony(
                            mesh,
                            wall,
                            [
                                (op.x[0] - 0.33).max(0.13),
                                (op.x[1] + 0.33).min(length - 0.13),
                            ],
                            op.y[0] - 0.13,
                        );
                    } else if front && rng.f() < 0.16 {
                        let mid = (op.x[0] + op.x[1]) * 0.5;
                        anchors.push(Anchor::new(
                            Kind::WindowBox,
                            wall.point(mid, op.y[0] - 0.03, 0.19),
                            at(wall.out, 0.0),
                            Vec3::new((op.x[1] - op.x[0]) * 0.83, 0.73, 0.72),
                            rng.next_u64(),
                        ));
                    }
                }
            }
            if floor > 0 && matches!(spec.finish, Finish::Villa | Finish::Merchant) {
                wall.panel(
                    mesh,
                    [0.06, length - 0.06],
                    [start - 0.065, start + 0.045],
                    0.035,
                    LIMESTONE,
                );
            }
        }
        // Quoins and the eave courses give corners readable construction
        // faces. The amount of vertical articulation varies with the building.
        if matches!(spec.finish, Finish::Rusticated | Finish::Villa) && length > 2.40 {
            let n = ((shell.top - shell.base) / 0.27).ceil() as usize;
            for row in 0..n {
                let y = shell.base + row as f32 * 0.27;
                let q = if row % 2 == 0 { 0.24 } else { 0.15 };
                for x in [[0.003, q], [length - q, length - 0.003]] {
                    wall.panel(mesh, x, [y, (y + 0.25).min(shell.top)], 0.052, LIMESTONE);
                }
            }
        }
        wall.panel(
            mesh,
            [0.0, length],
            [shell.top - 0.12, shell.top - 0.028],
            0.10,
            LIMESTONE,
        );
        wall.panel(
            mesh,
            [0.0, length],
            [shell.top - 0.028, shell.top + 0.07],
            0.19,
            LIMESTONE,
        );
        if full && length >= 3.2 && rng.f() < 0.66 {
            gutter(mesh, wall, length, shell.base, shell.top, i % 2 == 0);
        }
    }
    roof(mesh, roof_faces, &shell, &spec, &mut rng);
}

#[derive(Clone, Copy)]
struct Plane {
    gradient: Vec2,
    offset: f32,
}

impl Plane {
    fn height(self, p: Vec2) -> f32 {
        self.gradient.dot(p) + self.offset
    }
}

// Split a roof by the active low plane. Keeping these polygons separate lets
// the roof renderer lay barrel tiles along the actual fall line.
fn clip(poly: &[Vec2], plane: Plane, other: Plane) -> Vec<Vec2> {
    let mut out = Vec::new();
    for (a, b) in poly
        .iter()
        .copied()
        .zip(poly.iter().copied().cycle().skip(1))
    {
        let da = plane.height(a) - other.height(a);
        let db = plane.height(b) - other.height(b);
        if da <= 0.0001 {
            out.push(a);
        }
        if (da < -0.0001 && db > 0.0001) || (da > 0.0001 && db < -0.0001) {
            out.push(a.lerp(b, (da / (da - db)).clamp(0.0, 1.0)));
        }
    }
    out
}

fn ground_polys(pts: &[Vec2]) -> Vec<Vec<Vec2>> {
    let convex = (0..pts.len()).all(|i| {
        (pts[i] - pts[(i + pts.len() - 1) % pts.len()]).perp_dot(pts[(i + 1) % pts.len()] - pts[i])
            >= -0.02
    });
    if convex {
        return vec![pts.to_vec()];
    }
    let mut ring: Vec<_> = (0..pts.len()).collect();
    let mut triangles = Vec::with_capacity(pts.len() - 2);
    while ring.len() >= 3 {
        let n = ring.len();
        let cut = (0..n).find_map(|i| {
            let prev = (i + n - 1) % n;
            let next = (i + 1) % n;
            let [a, b, c] = [pts[ring[prev]], pts[ring[i]], pts[ring[next]]];
            let valid = (b - a).perp_dot(c - b) > 0.0001
                && !ring.iter().enumerate().any(|(j, k)| {
                    j != prev && j != i && j != next && point_inside(pts[*k], &[a, b, c])
                });
            valid.then_some((i, vec![a, b, c]))
        });
        if let Some((i, tri)) = cut {
            triangles.push(tri);
            ring.remove(i);
        } else if let Some(i) = (0..n).find(|i| {
            (pts[ring[*i]] - pts[ring[(*i + n - 1) % n]])
                .perp_dot(pts[ring[(*i + 1) % n]] - pts[ring[*i]])
                .abs()
                < 0.0002
        }) {
            ring.remove(i);
        } else {
            break;
        }
    }
    triangles
}

fn roof(
    mesh: &mut Mesh,
    roof_faces: &mut Vec<RoofFace>,
    shell: &BuildingShell<'_>,
    style: &Style,
    rng: &mut Rng,
) {
    let (min, max) = bounds(shell.pts);
    let origin = (min + max) * 0.5;
    let long = shell
        .pts
        .iter()
        .copied()
        .zip(shell.pts.iter().copied().cycle().skip(1))
        .map(|(a, b)| b - a)
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .unwrap_or(Vec2::X)
        .normalize_or(Vec2::X);
    let cross = Vec2::new(-long.y, long.x);
    let limits = |axis: Vec2| {
        shell
            .pts
            .iter()
            .map(|p| (*p - origin).dot(axis))
            .fold([f32::INFINITY, f32::NEG_INFINITY], |[a, b], x| {
                [a.min(x), b.max(x)]
            })
    };
    let [min_v, max_v] = limits(cross);
    let [min_u, max_u] = limits(long);
    let pitch = match style.finish {
        Finish::Fisher => rng.range(0.27, 0.37),
        Finish::Villa => rng.range(0.38, 0.51),
        _ => rng.range(0.35, 0.55),
    };
    // Preserve the OSM polygon. Roof plans fit its actual outline and use
    // either a continuous cross ridge or two shorter hipped ends.
    let hipped = !matches!(style.finish, Finish::Merchant | Finish::Limewash);
    let run = (max_v - min_v).max(0.5);
    let eave = shell.top + 0.05;
    let planes = [
        Plane {
            gradient: cross * pitch,
            offset: -min_v * pitch,
        },
        Plane {
            gradient: -cross * pitch,
            offset: max_v * pitch,
        },
        Plane {
            gradient: long * pitch * 1.25,
            offset: -min_u * pitch * 1.25,
        },
        Plane {
            gradient: -long * pitch * 1.25,
            offset: max_u * pitch * 1.25,
        },
    ];
    let roof_planes = &planes[..if hipped { 4 } else { 2 }];
    let roof = Paint::new(mat::ROOF_TILE, style.roof);
    for outline in ground_polys(shell.pts) {
        let local: Vec<_> = outline.into_iter().map(|p| p - origin).collect();
        for (i, plane) in roof_planes.iter().copied().enumerate() {
            let mut face = local.clone();
            for (j, other) in roof_planes.iter().copied().enumerate() {
                if i != j {
                    face = clip(&face, plane, other);
                }
            }
            if face.len() < 3 || area(&face).abs() < 0.001 {
                continue;
            }
            let mut pts: Vec<_> = face
                .iter()
                .rev()
                .map(|p| at(*p + origin, eave + plane.height(*p).max(0.0)))
                .collect();
            for i in 1..pts.len() - 1 {
                triangle(mesh, [pts[0], pts[i], pts[i + 1]], roof);
            }
            if shell.detailed_tiles && area(&face) > 2.0 {
                roof_faces.push(RoofFace {
                    pts: std::mem::take(&mut pts),
                    tint: style.roof,
                });
            }
        }
    }
    let height = |p: Vec2| {
        eave + roof_planes
            .iter()
            .map(|plane| plane.height(p - origin))
            .fold(f32::INFINITY, f32::min)
            .max(0.0)
    };
    for (a, b) in shell
        .pts
        .iter()
        .copied()
        .zip(shell.pts.iter().copied().cycle().skip(1))
    {
        let mut cuts = vec![0.0_f32, 1.0];
        for (i, plane) in roof_planes.iter().enumerate() {
            for other in &roof_planes[i + 1..] {
                let da = plane.height(a - origin) - other.height(a - origin);
                let db = plane.height(b - origin) - other.height(b - origin);
                if da * db < -0.0001 {
                    cuts.push(da / (da - db));
                }
            }
        }
        cuts.sort_by(f32::total_cmp);
        for row in cuts.windows(2).filter(|x| x[1] - x[0] > 0.001) {
            let (p, q) = (a.lerp(b, row[0]), a.lerp(b, row[1]));
            mesh.quad_metric(
                [
                    at(q, shell.top - 0.015),
                    at(p, shell.top - 0.015),
                    at(p, height(p)),
                    at(q, height(q)),
                ],
                &style.wall,
            );
        }
    }
    if run > 3.0 && rng.f() > 0.19 {
        let p = origin
            + long * ((max_u - min_u) * rng.range(-0.30, 0.30))
            + cross * run * rng.range(-0.18, 0.18);
        if point_inside(p, shell.pts) {
            let y = height(p);
            let fit = Wall::between(p - long * 0.34, p + long * 0.34);
            fit.slab(
                mesh,
                [0.02, 0.66],
                [y - 0.28, y + 0.73],
                [-0.26, 0.24],
                0.046,
                style.wall,
            );
            fit.slab(
                mesh,
                [-0.04, 0.73],
                [y + 0.69, y + 0.80],
                [-0.33, 0.32],
                0.036,
                LIMESTONE,
            );
            let terracotta = Paint::new(mat::TERRACOTTA, [0.67, 0.39, 0.24]);
            for u in [-0.14, 0.16] {
                mesh.cylinder(
                    Mat4::from_translation(at(p + long * u, y + 0.79)),
                    0.116,
                    0.100,
                    0.19,
                    9,
                    false,
                    &terracotta,
                );
                mesh.cylinder(
                    Mat4::from_translation(at(p + long * u, y + 0.96)),
                    0.113,
                    0.113,
                    0.034,
                    9,
                    false,
                    &terracotta,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kotor_waterfront_concave_cover_has_no_convex_hull_overhang() {
        let l = [
            Vec2::new(0.0, 0.0),
            Vec2::new(10.0, 0.0),
            Vec2::new(10.0, 4.0),
            Vec2::new(3.0, 4.0),
            Vec2::new(3.0, 8.0),
            Vec2::new(0.0, 8.0),
        ];
        let split = ground_polys(&l);
        let fill = split.iter().map(|p| area(p)).sum::<f32>();
        assert!((fill - area(&l)).abs() < 0.0001, "{fill}");
        let gable = Plane {
            gradient: Vec2::X,
            offset: 0.0,
        };
        let other = Plane {
            gradient: -Vec2::X,
            offset: 10.0,
        };
        assert!(
            split
                .iter()
                .flat_map(|p| clip(p, gable, other))
                .all(|p| p.x <= 5.001)
        );
    }

    #[test]
    fn kotor_waterfront_apertures_replace_the_outer_plane() {
        let mut mesh = Mesh::new();
        let wall = Wall::between(Vec2::ZERO, Vec2::X * 6.0);
        let aperture = Opening {
            x: [2.4, 3.6],
            y: [1.0, 2.4],
            door: false,
        };
        punch_course(&mut mesh, wall, 6.0, [0.0, 3.0], &[aperture], LIMESTONE);
        assert_eq!(mesh.triangle_count(), 8);
        assert!(mesh.vertices.iter().all(|v| v.normal[2] < -0.99));
        for tri in mesh.indices.chunks_exact(3) {
            let a = mesh.vertices[tri[0] as usize].pos;
            let b = mesh.vertices[tri[1] as usize].pos;
            let c = mesh.vertices[tri[2] as usize].pos;
            let x = (a[0] + b[0] + c[0]) / 3.0;
            let y = (a[1] + b[1] + c[1]) / 3.0;
            assert!(!(2.4..3.6).contains(&x) || !(1.0..2.4).contains(&y));
        }
    }
}
