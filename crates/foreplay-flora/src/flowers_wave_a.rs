// SPDX-License-Identifier: MPL-2.0
//! Morphology fixtures for the first flower wave. Sizes are authored estimates.

use super::*;
use bevy_math::Quat;

/// Local tangent-plane sample for a pond-rooted specimen, in metres.
/// `height_m` is the surface height at the planted root's horizontal location.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlowerWaterSample {
    pub height_m: f32,
    pub normal: Vec3,
}

impl FlowerWaterSample {
    pub const fn flat(height_m: f32) -> Self {
        Self {
            height_m,
            normal: Vec3::Y,
        }
    }
}

struct WaterPlane {
    height: f32,
    normal: Vec3,
}

impl WaterPlane {
    fn new(sample: FlowerWaterSample, nominal_height: f32) -> Self {
        let normal = sample
            .normal
            .try_normalize()
            .filter(|n| n.is_finite() && n.y >= 0.5);
        Self {
            height: if sample.height_m.is_finite() {
                sample.height_m.max(0.0)
            } else {
                nominal_height
            },
            normal: normal.unwrap_or(Vec3::Y),
        }
    }

    fn surface(&self, point: Vec3) -> Vec3 {
        let horizontal = point.with_y(0.0);
        horizontal.with_y(self.height - self.normal.dot(horizontal) / self.normal.y)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Slipper {
    back: Vec3,
    forward: Vec3,
    width: f32,
    reach: f32,
    depth: f32,
    mouth: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SunDisk {
    head: Head,
    radius: f32,
    depth: f32,
    phase: f32,
    scale: f32,
    opened: f32,
}

#[derive(Clone, Copy, Debug)]
struct Pad {
    center: Vec3,
    radius: f32,
    azimuth: f32,
    freeboard: f32,
}

#[derive(Clone, Debug)]
pub(super) struct Lily {
    pads: [Pad; 3],
    flower_center: Vec3,
    bloom: Vec<Part>,
    scale: f32,
}

impl Grower {
    pub(super) fn ladys_slipper(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        for i in 0..5 {
            let base = stem.center(0.22 + i as f32 * 0.145);
            let outward = circular(phase + i as f32 * 2.49 + self.varied(0.21));
            let size = 1.0 - 0.11 * i as f32;
            self.blade(
                base,
                outward + Vec3::Y * (0.61 + 0.22 * i as f32),
                Vec3::Y,
                [0.126 * s * size, 0.038 * s * size],
                Chart {
                    width: [0.11, 0.64, 0.97, 0.94, 0.69, 0.016],
                    ..OVAL
                },
                pigment(
                    [0.034, 0.094, 0.024],
                    [0.101, 0.241, 0.065],
                    [0.180, 0.298, 0.081],
                    0.67,
                    0.0,
                ),
                FlowerOrgan::Leaf,
            );
        }
        let outward = circular(phase);
        let right = Vec3::Y.cross(outward);
        let joint = stem.end;
        let striped = pigment(
            [0.135, 0.047, 0.025],
            [0.20, 0.083, 0.031],
            [0.052, 0.013, 0.018],
            0.72,
            0.24,
        );
        self.blade(
            joint,
            Vec3::Y + 0.16 * outward,
            outward,
            [0.042 * s, 0.018 * s],
            Chart {
                width: [0.09, 0.52, 0.89, 0.88, 0.48, 0.014],
                hook: 0.095,
                ..OVAL
            },
            striped,
            FlowerOrgan::Sepal,
        );
        self.blade(
            joint,
            -Vec3::Y + outward * 0.34,
            outward,
            [0.037 * s, 0.017 * s],
            OVAL,
            striped,
            FlowerOrgan::Sepal,
        );
        for sign in [-1.0, 1.0] {
            let chart = Chart {
                width: [0.27, 0.88, 0.98, 0.75, 0.39, 0.010],
                arch: 0.14,
                hook: -0.16,
                cup: 0.05,
                ripple: 0.023,
                torsion: sign * (2.8 + self.varied(0.28)) * self.stage.spread,
                ..TEPAL
            };
            let splay = 0.36 + 0.64 * self.stage.spread;
            let axis =
                right * sign * splay + Vec3::Y * (0.46 - 1.03 * self.stage.spread) + outward * 0.06;
            self.blade(
                joint + right * (sign * 0.003 * s),
                axis,
                outward,
                [0.057 * s * (0.59 + 0.41 * self.stage.spread), 0.0084 * s],
                chart,
                striped,
                FlowerOrgan::Petal,
            );
        }
        let column = joint + outward * 0.0090 * s + Vec3::Y * 0.0045 * s;
        self.tube(
            joint,
            joint.lerp(column, 0.5),
            column,
            [0.0037 * s, 0.0025 * s],
            plain([0.74, 0.61, 0.20]),
            FlowerOrgan::Center,
        );
        self.parts.push(Part::Slipper(Slipper {
            back: joint,
            forward: outward,
            width: 0.0178 * s * (0.60 + 0.40 * self.stage.spread),
            reach: 0.036 * s * (0.65 + 0.35 * self.stage.spread),
            depth: 0.024 * s * (0.61 + 0.39 * self.stage.spread),
            mouth: 0.17 + 0.83 * self.stage.spread,
        }));
    }

    pub(super) fn sunflower(&mut self, stem: Tube, phase: f32) {
        let s = self.scale;
        for i in 0..8 {
            let outward = circular(phase + i as f32 * GOLDEN_ANGLE + self.varied(0.25));
            let base = stem.center(0.19 + i as f32 * 0.094);
            let leaf_size = s * (1.0 - 0.081 * i as f32);
            let socket = base + outward * 0.096 * leaf_size + Vec3::Y * 0.018 * leaf_size;
            self.stem(
                base,
                base.lerp(socket, 0.57) + Vec3::Y * 0.011 * leaf_size,
                socket,
                [0.0029 * leaf_size, 0.0015 * leaf_size],
            );
            self.leaf(
                socket,
                outward + Vec3::Y * (0.10 + 0.043 * i as f32),
                [0.192 * leaf_size, 0.122 * leaf_size],
                Chart {
                    width: [0.28, 0.99, 1.0, 0.83, 0.48, 0.012],
                    arch: 0.19,
                    hook: -0.24,
                    ripple: 0.044,
                    ..OVAL
                },
            );
        }
        let head = Head::new(
            stem.end,
            circular(phase) + Vec3::Y * (0.22 - 0.38 * self.stage.spent),
        );
        let radius = 0.078 * s * (0.68 + 0.32 * self.stage.spread);
        let disk = SunDisk {
            head,
            radius,
            depth: 0.019 * s,
            phase,
            scale: s,
            opened: self.stage.spread * (1.0 - 0.95 * self.stage.spent),
        };
        let ray = pigment(
            [0.72, 0.31, 0.020],
            [0.98, 0.66, 0.060],
            [0.95, 0.52, 0.031],
            0.47,
            0.09,
        );
        let ray_chart = Chart {
            width: [0.12, 0.55, 0.88, 1.0, 0.94, 0.27],
            ripple: 0.020,
            hook: -0.23,
            ..RAY
        };
        self.whorl(
            head,
            35,
            phase,
            radius * 0.96,
            0.07,
            [0.070 * s, 0.022 * s],
            ray_chart,
            ray,
        );
        let bract = pigment(
            [0.047, 0.108, 0.022],
            [0.101, 0.190, 0.056],
            [0.145, 0.216, 0.062],
            0.55,
            0.0,
        );
        for row in 0..3 {
            for i in 0..16 {
                let angle = phase + TAU * (i as f32 + 0.54 * row as f32) / 16.0;
                let radial = head.radial(angle);
                let socket = disk.faces(angle, 0.84 - 0.26 * row as f32, false);
                self.blade(
                    socket,
                    radial - head.axis * 0.17,
                    -head.axis,
                    [(0.026 + 0.006 * row as f32) * s, 0.016 * s],
                    TEPAL,
                    bract,
                    FlowerOrgan::Sepal,
                );
            }
        }
        self.parts.push(Part::SunDisk(disk));
    }

    pub(super) fn water_lily(&mut self, phase: f32) -> Lily {
        let s = self.scale;
        let pads = std::array::from_fn(|i| {
            let azimuth = phase + i as f32 * GOLDEN_ANGLE + self.varied(0.30);
            Pad {
                center: circular(azimuth) * (0.19 + i as f32 * 0.045) * s,
                radius: (0.098 + 0.017 * i as f32 + self.varied(0.010)) * s,
                azimuth,
                freeboard: (0.004 + self.varied(0.0012)) * s,
            }
        });
        let head = Head::new(Vec3::ZERO, Vec3::Y);
        let outer = pigment(
            [0.41, 0.52, 0.25],
            [0.91, 0.94, 0.87],
            [0.70, 0.77, 0.56],
            0.27,
            0.13,
        );
        let inner = pigment(
            [0.78, 0.70, 0.29],
            [0.96, 0.94, 0.85],
            [0.82, 0.80, 0.51],
            0.18,
            0.18,
        );
        let green_sepal = pigment(
            [0.035, 0.087, 0.025],
            [0.150, 0.218, 0.097],
            [0.213, 0.263, 0.116],
            0.24,
            0.0,
        );
        let mut chart = Chart {
            width: [0.11, 0.57, 0.86, 1.0, 0.71, 0.022],
            arch: 0.012,
            hook: 0.13,
            cup: 0.098,
            ..TEPAL
        };
        for i in 0..4 {
            let radial = head.radial(phase + i as f32 * TAU / 4.0);
            self.blade(
                radial * 0.007 * s,
                radial - Vec3::Y * 0.13,
                -Vec3::Y,
                [0.074 * s, 0.027 * s],
                chart,
                green_sepal,
                FlowerOrgan::Sepal,
            );
        }
        for row in 0..4 {
            let r = row as f32;
            chart.cup = 0.09 + 0.027 * r;
            let inner_head = Head {
                root: head.root + Vec3::Y * 0.004 * r * s,
                ..head
            };
            self.whorl(
                inner_head,
                7 + row % 2,
                phase + r * 0.327,
                (0.024 - 0.0038 * r) * s,
                0.02 + r * 0.31,
                [(0.085 - 0.0135 * r) * s, (0.028 - 0.0032 * r) * s],
                chart,
                if row < 2 { outer } else { inner },
            );
        }
        let gold = [plain([0.86, 0.59, 0.058]), plain([0.97, 0.69, 0.081])];
        for row in 0..3 {
            self.stamens(
                head,
                16,
                (0.004 + row as f32 * 0.0036) * s,
                (0.026 - 0.003 * row as f32) * s,
                0.005 * s,
                gold,
            );
        }
        Lily {
            pads,
            flower_center: circular(phase + 1.13) * 0.065 * s,
            bloom: std::mem::take(&mut self.parts),
            scale: s,
        }
    }
}

impl Slipper {
    fn point(self, t: f32, angle: f32, inner: bool) -> Vec3 {
        let right = Vec3::Y.cross(self.forward);
        let (sin, cos) = angle.sin_cos();
        let profile = (t * PI * 0.5).cos().max(0.0).sqrt();
        let shoulder = (PI * t.powf(0.72)).sin();
        let shell = if inner { 0.88 } else { 1.0 };
        let transverse = (0.52 * self.mouth + shoulder * 0.61) * self.width * profile * shell;
        let axial = (0.31 * self.mouth + shoulder * 0.30) * self.reach * profile * shell;
        let floor = if inner { 0.12 } else { 0.0 };
        self.back
            + right * (transverse * cos * (1.0 + 0.057 * sin))
            + self.forward * (self.reach * (0.25 + 0.25 * t) + axial * sin)
            + Vec3::Y * (self.depth * (0.08 - (1.0 - floor) * t + 0.081 * sin * (1.0 - t)))
    }

    fn color(self, t: f32, angle: f32, inner: bool) -> Vec3 {
        let sunflower_yellow = Vec3::new(0.97, 0.72, 0.029);
        if !inner {
            let golden = Vec3::new(0.90, 0.49, 0.025);
            return sunflower_yellow.lerp(golden, t * 0.61 + 0.11 * angle.sin().abs());
        }
        let mottled =
            (t * 86.0 + angle.sin() * 9.1).cos() * (angle * 15.0 + (t * 17.1).sin()).sin();
        let speckling = (4.0 * (mottled - 0.57)).clamp(0.0, 0.66) * (1.0 - 0.7 * t);
        sunflower_yellow
            .lerp(Vec3::new(0.65, 0.39, 0.054), t * t * 0.69)
            .lerp(Vec3::new(0.49, 0.052, 0.029), speckling)
    }
}

impl SunDisk {
    fn front(self, r: f32) -> f32 {
        self.depth * (1.0 - 0.56 * r * r)
    }

    fn faces(self, theta: f32, r: f32, front: bool) -> Vec3 {
        let offset = if front {
            self.front(r)
        } else {
            self.front(1.0) - self.depth * (1.0 - r * r)
        };
        self.head.root + self.head.axis * offset + self.head.radial(theta) * (r * self.radius)
    }
}

impl Mesher {
    /// Join a pair of welded cyclic rings. Each call emits out-facing triangles
    /// when the radial angle runs clockwise from the advance direction.
    fn stitch_rings(&mut self, a: u32, b: u32, count: u32) {
        for i in 0..count {
            let next = (i + 1) % count;
            self.mesh.indices.extend_from_slice(&[
                a + i,
                b + i,
                a + next,
                a + next,
                b + i,
                b + next,
            ]);
        }
    }

    fn fan_ring(&mut self, anchor: u32, ring: u32, sides: u32, reverse: bool) {
        for i in 0..sides {
            let a = ring + i;
            let b = ring + (i + 1) % sides;
            let triangle = if reverse {
                [anchor, b, a]
            } else {
                [anchor, a, b]
            };
            self.mesh.indices.extend_from_slice(&triangle);
        }
    }

    pub(super) fn slipper(&mut self, pouch: Slipper) {
        let (rows, chart_sides) = self.lod.chart_subdivisions();
        let sides = 6 * chart_sides;
        let pose = self.pose;
        let outer_pole = self.mesh.vertices.len() as u32;
        let point = |t, theta, inner| pose.bend(pouch.point(t, theta, inner));
        self.vertex(
            point(1.0, 0.0, false),
            -Vec3::Y,
            pouch.color(1.0, 0.0, false),
            [0.5, 0.0],
            FlowerOrgan::Petal,
            0.43,
        );

        // From the outer pole, climb the outside, roll over the continuous rim
        // and wind back down the papery inner wall. Angular neighbors share
        // indices around the full pouch, including the rim.
        for ring in 0..=(2 * rows) {
            let base = self.mesh.vertices.len() as u32;
            let inner = ring > rows;
            let rim = ring == rows;
            let t = if rim {
                0.0
            } else if inner {
                (ring - rows - 1) as f32 / rows as f32
            } else {
                (rows - ring - 1) as f32 / rows as f32
            };
            for j in 0..sides {
                let angle = TAU * j as f32 / sides as f32;
                let (position, normal) = if rim {
                    let outer = pouch.point(0.0, angle, false);
                    let inner = pouch.point(0.0, angle, true);
                    (
                        pose.bend(outer.lerp(inner, 0.5) + Vec3::Y * pouch.depth * 0.029),
                        Vec3::Y,
                    )
                } else {
                    let span = point(t, angle + 0.006, inner) - point(t, angle - 0.006, inner);
                    let depth = point((t + 0.005).min(1.0), angle, inner)
                        - point((t - 0.005).max(0.0), angle, inner);
                    let normal = span.cross(depth).try_normalize().unwrap_or(Vec3::Y);
                    (point(t, angle, inner), if inner { -normal } else { normal })
                };
                self.vertex(
                    position,
                    normal,
                    pouch.color(t, angle, inner),
                    [0.5 + 0.5 * angle.cos(), 1.0 - t],
                    FlowerOrgan::Petal,
                    0.43,
                );
            }
            if ring == 0 {
                self.fan_ring(outer_pole, base, sides, false);
            } else {
                self.stitch_rings(base - sides, base, sides);
            }
        }

        let inner_pole = self.mesh.vertices.len() as u32;
        self.vertex(
            point(1.0, 0.0, true),
            Vec3::Y,
            pouch.color(1.0, 0.0, true),
            [0.5, 0.0],
            FlowerOrgan::Petal,
            0.43,
        );
        self.fan_ring(inner_pole, inner_pole - sides, sides, true);
    }

    pub(super) fn sun_disk(&mut self, disk: SunDisk) {
        let (rows, chart_sides) = self.lod.chart_subdivisions();
        let sectors = chart_sides * 8;
        let rows = rows / 2;
        let back_pole = self.mesh.vertices.len() as u32;
        let axis = disk.head.axis;
        let pigment = |r: f32, theta: f32, front: bool| {
            if front {
                let pattern =
                    0.5 + 0.5 * (theta * 21.0 + r * 55.0).sin() * (theta * 34.0 - r * 58.0).sin();
                let shade = r.powi(3) * disk.opened * 0.81 + pattern * r * 0.16;
                Vec3::new(0.089, 0.069, 0.018).lerp(Vec3::new(0.59, 0.33, 0.029), shade.min(1.0))
            } else {
                Vec3::new(0.073, 0.139, 0.036)
            }
        };
        self.vertex(
            self.pose.bend(disk.faces(0.0, 0.0, false)),
            -axis,
            pigment(0.0, 0.0, false),
            [0.5, 0.5],
            FlowerOrgan::Center,
            0.0,
        );
        for ring in 1..(2 * rows) {
            let base = self.mesh.vertices.len() as u32;
            let front = ring >= rows;
            let r = (if front { 2 * rows - ring } else { ring }) as f32 / rows as f32;
            for i in 0..sectors {
                let theta = TAU * i as f32 / sectors as f32;
                let outward = disk.head.radial(theta);
                let normal = if front {
                    (axis + outward * (disk.depth / disk.radius * 1.12 * r)).normalize()
                } else {
                    (-axis + outward * (disk.depth / disk.radius * 2.0 * r)).normalize()
                };
                let uv = [0.5 + 0.5 * r * theta.cos(), 0.5 + 0.5 * r * theta.sin()];
                self.vertex(
                    self.pose.bend(disk.faces(theta, r, front)),
                    normal,
                    pigment(r, theta, front),
                    uv,
                    FlowerOrgan::Center,
                    0.0,
                );
            }
            if ring == 1 {
                self.fan_ring(back_pole, base, sectors, true);
            } else {
                // Head basis uses positive rotation about the head's axis.
                self.stitch_rings(base, base - sectors, sectors);
            }
        }
        let face_pole = self.mesh.vertices.len() as u32;
        self.vertex(
            self.pose.bend(disk.faces(0.0, 0.0, true)),
            axis,
            pigment(0.0, 0.0, true),
            [0.5, 0.5],
            FlowerOrgan::Center,
            0.0,
        );
        self.fan_ring(face_pole, face_pole - sectors, sectors, false);
        self.sun_florets(disk);
    }

    fn sun_florets(&mut self, disk: SunDisk) {
        const COUNT: usize = 577;
        let (stride, points) = match self.lod {
            FlowerLod::Close => (1, 10),
            FlowerLod::Mid => (2, 5),
            FlowerLod::Far => (8, 5),
        };
        let axis = disk.head.axis;
        let spacing = disk.radius * 0.94 / (COUNT as f32).sqrt();
        for i in (0..COUNT).step_by(stride) {
            let r = ((i as f32 + 0.44) / COUNT as f32).sqrt() * 0.973;
            let angle = disk.phase + i as f32 * GOLDEN_ANGLE;
            let start = disk.faces(angle, r, true) - axis * (0.0003 * disk.scale);
            let wave = (r - (0.935 - 0.46 * disk.opened)) * 7.2;
            let bloom = wave.clamp(0.0, 1.0);
            let size = spacing * (0.64 + 0.62 * bloom + 0.038 * (i as f32 * 4.7).sin());
            let length = (0.00085 + 0.0031 * bloom) * disk.scale;
            let color = Vec3::new(0.136, 0.105, 0.027).lerp(Vec3::new(0.96, 0.54, 0.048), bloom);
            let inner = color * (0.67 - 0.23 * bloom);
            let base = self.mesh.vertices.len() as u32;
            // Tiny fused florets have a slightly sunk opening and rim lobes.
            for ring in 0..=1 {
                for j in 0..points {
                    let turn = TAU * j as f32 / points as f32 + angle;
                    let radial = disk.head.radial(turn);
                    let scallop = 0.78 + 0.22 * (0.5 + 0.5 * (turn * 5.0 - angle * 5.0).cos());
                    let (rad, axial) = if ring == 0 {
                        (size * 0.52, 0.0)
                    } else {
                        (size * scallop, length * scallop)
                    };
                    let normal = (radial + axis * (0.42 - 0.21 * ring as f32)).normalize();
                    let point = self.pose.bend(start + radial * rad + axis * axial);
                    self.vertex(
                        point,
                        normal,
                        color * (0.75 + 0.25 * scallop),
                        [0.5, ring as f32],
                        FlowerOrgan::Center,
                        0.02,
                    );
                }
            }
            self.stitch_rings(base + points, base, points);
            let center = self.mesh.vertices.len() as u32;
            self.vertex(
                self.pose.bend(start + axis * (0.71 * length)),
                axis,
                inner,
                [0.5, 1.0],
                FlowerOrgan::Center,
                0.02,
            );
            self.fan_ring(center, base + points, points, false);
        }
    }
}

impl Mesher {
    pub(super) fn lily(&mut self, lily: &Lily, sample: FlowerWaterSample) {
        let water = WaterPlane::new(sample, self.pose.height);
        let rotation = Quat::from_rotation_arc(Vec3::Y, water.normal);
        let s = lily.scale;
        for pad in lily.pads {
            let contact = water.surface(pad.center) + water.normal * pad.freeboard;
            self.lily_tether(contact, s, 0.0031);
            self.lily_pad(pad, contact, rotation);
        }
        let socket = water.surface(lily.flower_center) + water.normal * (0.016 * s);
        self.lily_tether(socket, s, 0.0043);
        let first = self.mesh.vertices.len();
        for &part in &lily.bloom {
            self.part(part);
        }
        for vertex in &mut self.mesh.vertices[first..] {
            vertex.position = socket + rotation * vertex.position;
            vertex.normal = rotation * vertex.normal;
        }
    }

    fn lily_tether(&mut self, end: Vec3, scale: f32, radius: f32) {
        self.tube(Tube {
            origin: Vec3::ZERO,
            control: end * 0.38 + Vec3::Y * (0.17 * end.y),
            end,
            root_radius: radius * scale,
            tip_radius: radius * 0.60 * scale,
            pigment: stem_green(),
            organ: FlowerOrgan::Stem,
        });
    }

    fn lily_pad(&mut self, pad: Pad, center: Vec3, rotation: Quat) {
        let (rows, count) = self.lod.chart_subdivisions();
        let rows = rows / 2;
        let cols = 8 * count;
        let pole = self.mesh.vertices.len() as u32;
        let up = rotation * Vec3::Y;
        let vein_main = Vec3::new(0.162, 0.244, 0.076);
        self.vertex(
            center,
            up,
            vein_main * 0.72,
            [0.5, 0.5],
            FlowerOrgan::Leaf,
            0.18,
        );
        let point = |r: f32, u: f32| {
            let gap = (0.14 + 0.12 * r * r) * (0.71 + 0.29 * r);
            let angle = pad.azimuth + PI + gap + (TAU - 2.0 * gap) * u;
            let outline = 1.0
                + 0.037 * (angle * 2.0 + pad.azimuth).cos()
                + 0.014 * (angle * 5.0 - pad.azimuth).sin()
                + 0.010 * (angle * 11.0 + pad.azimuth).sin();
            let lift = (0.019 * r - 0.042 * r * r
                + 0.023 * r.powi(5) * (angle * 6.0 + pad.azimuth).sin())
                * pad.radius;
            circular(angle) * (r * pad.radius * outline) + Vec3::Y * lift
        };
        for i in 1..=rows {
            let r = i as f32 / rows as f32;
            let base = self.mesh.vertices.len() as u32;
            for j in 0..=cols {
                let q = j as f32 / cols as f32;
                let along = point((r + 0.005).min(1.0), q) - point((r - 0.005).max(0.0), q);
                let across = point(r, (q + 0.003).min(1.0)) - point(r, (q - 0.003).max(0.0));
                let normal = rotation * across.cross(along).try_normalize().unwrap_or(Vec3::Y);
                let rest = point(r, q);
                let vein = ((q * 18.0 + 0.26 * (r * 3.0).sin()) * PI)
                    .cos()
                    .abs()
                    .powi(16);
                let algae = 0.5
                    + 0.5 * (r * 17.0 + q * 52.0 + pad.azimuth).sin() * (q * 37.0 - r * 11.0).sin();
                let color = Vec3::new(0.046, 0.125, 0.039)
                    .lerp(Vec3::new(0.124, 0.192, 0.054), algae * 0.43 + 0.31 * r)
                    .lerp(vein_main, 0.34 * vein + 0.25 * (1.0 - r));
                let uv = [
                    0.5 + rest.x * 0.46 / pad.radius,
                    0.5 + rest.z * 0.46 / pad.radius,
                ];
                self.vertex(
                    center + rotation * rest,
                    normal,
                    color,
                    uv,
                    FlowerOrgan::Leaf,
                    0.18,
                );
            }
            for j in 0..cols {
                if i == 1 {
                    self.mesh
                        .indices
                        .extend_from_slice(&[pole, base + j + 1, base + j]);
                } else {
                    let a = base + j - (cols + 1);
                    let b = a + 1;
                    let c = base + j;
                    let d = c + 1;
                    self.mesh.indices.extend_from_slice(&[a, b, c, b, d, c]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn extended_species_have_finite_nondegenerate_meshes_and_ascending_detail() {
        assert_eq!(FlowerSpecies::ALL.len(), 12);
        for species in FlowerSpecies::WAVE_A {
            assert!(!FlowerSpecies::ALL.contains(&species));
            let plant = grow_flower(&FlowerRecipe::new(species, 118));
            let wind = FlowerWind {
                direction: Vec3::X,
                speed_mps: 2.8,
                time_s: 1.25,
            };
            let mut last = 0;
            for lod in [FlowerLod::Far, FlowerLod::Mid, FlowerLod::Close] {
                let mesh = plant.mesh(lod, wind);
                assert!(mesh.triangle_count() > last, "{species:?}: {lod:?}");
                assert!(
                    mesh.vertices.iter().all(|v| {
                        v.position.is_finite()
                            && v.normal.is_finite()
                            && (v.normal.length() - 1.0).abs() < 1.0e-3
                    }),
                    "{species:?}: {lod:?}"
                );
                for tri in mesh.indices.chunks_exact(3) {
                    let a = mesh.vertices[tri[0] as usize].position;
                    let b = mesh.vertices[tri[1] as usize].position;
                    let c = mesh.vertices[tri[2] as usize].position;
                    assert!(
                        (b - a).cross(c - a).length_squared() > 0.0,
                        "{species:?}: {lod:?}, {tri:?}"
                    );
                }
                last = mesh.triangle_count();
            }
        }
    }

    #[test]
    fn slipper_is_a_welded_shell_with_an_open_cavity() {
        let specimen = grow_flower(&FlowerRecipe::new(FlowerSpecies::YellowLadysSlipper, 917));
        let slipper = specimen
            .parts
            .iter()
            .find_map(|part| match part {
                Part::Slipper(pouch) => Some(*pouch),
                _ => None,
            })
            .unwrap();
        assert!(slipper.point(1.0, 0.0, true).y > slipper.point(1.0, 0.0, false).y);
        let lateral = slipper
            .point(0.0, 0.0, true)
            .distance(slipper.point(0.0, PI, true));
        assert!(lateral > 0.013);
        let mouth_center = slipper
            .point(0.0, 0.0, true)
            .lerp(slipper.point(0.0, PI, true), 0.5);
        let mut mesher = Mesher {
            mesh: FlowerMesh::default(),
            lod: FlowerLod::Mid,
            pose: Pose::new(&specimen, FlowerWind::still()),
        };
        mesher.slipper(slipper);
        let mut edges = HashMap::new();
        let mut cavity_floor = false;
        for tri in mesher.mesh.indices.chunks_exact(3) {
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
            // Project an elevated ray through the mouth. Its first hit is
            // below the rim on the inner floor, rather than on a mouth cap.
            let [a, b, c] =
                [tri[0], tri[1], tri[2]].map(|i| mesher.mesh.vertices[i as usize].position);
            let u = b - a;
            let v = c - a;
            let p = mouth_center - a;
            let delta = u.x * v.z - u.z * v.x;
            if delta.abs() > 1.0e-9 {
                let s = (p.x * v.z - p.z * v.x) / delta;
                let t = (u.x * p.z - u.z * p.x) / delta;
                if s >= 0.0 && t >= 0.0 && s + t <= 1.0 {
                    let y = a.y + s * u.y + t * v.y;
                    assert!(y < mouth_center.y - 0.005);
                    cavity_floor = true;
                }
            }
        }
        assert!(cavity_floor && edges.values().all(|&references| references == 2));
    }

    #[test]
    fn sunflower_disc_and_rays_follow_the_same_loaded_head() {
        let plant = grow_flower(&FlowerRecipe::new(FlowerSpecies::CommonSunflower, 421));
        let disk = plant
            .parts
            .iter()
            .find_map(|part| match part {
                Part::SunDisk(disk) => Some(*disk),
                _ => None,
            })
            .unwrap();
        let wind = FlowerWind {
            direction: Vec3::X,
            speed_mps: 5.0,
            time_s: 1.8,
        };
        let pose = Pose::new(&plant, wind);
        let mut unloaded = plant.clone();
        unloaded.head_load = 0.0;
        let lit = plant.mesh(FlowerLod::Mid, wind);
        let calm = plant.mesh(FlowerLod::Mid, FlowerWind::still());
        assert_eq!(lit.indices, calm.indices);
        assert!(
            lit.vertices
                .iter()
                .filter(|v| v.organ == FlowerOrgan::Center)
                .count()
                > 2_000
        );
        assert!(pose.bend(disk.head.root).distance(disk.head.root) > 0.025);
        assert!(pose.bend(disk.head.root).y < Pose::new(&unloaded, wind).bend(disk.head.root).y);
        assert_eq!(pose.bend(Vec3::ZERO), Vec3::ZERO);
        for blade in plant.parts.iter().filter_map(|part| match part {
            Part::Blade(blade) if blade.organ == FlowerOrgan::Petal => Some(blade),
            _ => None,
        }) {
            let rim = disk.faces(0.0, 1.0, true);
            let expected = disk.head.root
                + (blade.origin - disk.head.root).normalize() * disk.radius
                + disk.head.axis * (rim - disk.head.root).dot(disk.head.axis);
            let rest_clearance = expected.distance(blade.origin);
            let moved_clearance = pose.bend(expected).distance(pose.bend(blade.origin));
            assert!((moved_clearance - rest_clearance).abs() < 0.0009);
        }
    }

    #[test]
    fn lily_flower_and_pads_follow_surface_with_fixed_bed_anchors() {
        let plant = grow_flower(&FlowerRecipe::new(FlowerSpecies::FragrantWaterLily, 810));
        let lily = plant.floating.as_ref().unwrap();
        let wind = FlowerWind::still();
        let calm = plant.mesh_with_water(FlowerLod::Mid, wind, FlowerWaterSample::flat(0.29));
        let ripple = FlowerWaterSample {
            height_m: 0.37,
            normal: Vec3::new(0.12, 1.0, -0.14),
        };
        let moved = plant.mesh_with_water(FlowerLod::Mid, wind, ripple);
        assert_eq!(calm.indices, moved.indices);
        let plane = WaterPlane::new(ripple, 0.29);
        let up = plane.normal;
        let pad_poles: Vec<_> = moved
            .vertices
            .iter()
            .filter(|v| v.organ == FlowerOrgan::Leaf && v.uv == [0.5, 0.5])
            .collect();
        assert_eq!(pad_poles.len(), lily.pads.len());
        for (v, pad) in pad_poles.into_iter().zip(lily.pads) {
            assert!(
                v.position
                    .distance(plane.surface(pad.center) + up * pad.freeboard)
                    < 1.0e-5
            );
            assert!(v.normal.distance(up) < 1.0e-5);
        }
        let root_radius = (lily.scale * 0.0031) * (0.975 + 0.028);
        assert!((moved.vertices[0].position.length() - root_radius).abs() < 1.0e-6);
        assert!((calm.vertices[0].position.length() - root_radius).abs() < 1.0e-6);
        let first_petal = |mesh: &FlowerMesh| {
            mesh.vertices
                .iter()
                .find(|v| v.organ == FlowerOrgan::Petal)
                .unwrap()
                .position
        };
        assert!(first_petal(&moved).y > first_petal(&calm).y + 0.045);
        assert_eq!(
            calm,
            plant.mesh_with_water(
                FlowerLod::Mid,
                wind,
                FlowerWaterSample {
                    height_m: 0.29,
                    normal: Vec3::NAN
                }
            )
        );
    }
}
