// SPDX-License-Identifier: MPL-2.0

use bevy_math::Vec3;

#[derive(Clone, Copy)]
pub(super) struct Impact {
    pub point: Vec3,
    pub normal: Vec3,
    pub time: f32,
    pub glazing: bool,
}

#[derive(Clone, Copy)]
struct Panel {
    min: Vec3,
    max: Vec3,
    arch_z: Option<f32>,
}

impl Panel {
    const fn new(min: [f32; 3], max: [f32; 3], arch_z: Option<f32>) -> Self {
        Self {
            min: Vec3::from_array(min),
            max: Vec3::from_array(max),
            arch_z,
        }
    }

    fn contains(self, point: Vec3) -> bool {
        point.cmpge(self.min).all() && point.cmple(self.max).all()
    }

    fn trace(self, from: Vec3, to: Vec3) -> Option<Impact> {
        let arch = self.arch_z.map(|z| Arch { z });
        if self.contains(from) && arch.as_ref().is_none_or(|arch| !arch.in_opening(from)) {
            return None;
        }
        let delta = to - from;
        let mut enter = 0.0_f32;
        let mut exit = 1.0_f32;
        let mut normal = Vec3::ZERO;
        for (axis, direction) in Vec3::AXES.into_iter().enumerate() {
            if delta[axis].abs() < 1.0e-7 {
                if from[axis] < self.min[axis] || from[axis] > self.max[axis] {
                    return None;
                }
                continue;
            }
            let near = (self.min[axis] - from[axis]) / delta[axis];
            let far = (self.max[axis] - from[axis]) / delta[axis];
            let (near, far, face) = if near < far {
                (near, far, -direction)
            } else {
                (far, near, direction)
            };
            if near > enter {
                enter = near;
                normal = face;
            }
            exit = exit.min(far);
            if enter > exit {
                return None;
            }
        }
        let mut point = from.lerp(to, enter);
        if let Some(arch) = arch.filter(|arch| arch.in_opening(point)) {
            if arch.in_opening(from.lerp(to, exit)) {
                return None;
            }
            // The opening is convex, so a segment starting in it has only one
            // exit into the fender. Locate that rim hit inside the panel slab.
            let mut low = enter;
            let mut high = exit;
            for _ in 0..13 {
                let mid = (low + high) * 0.5;
                if arch.in_opening(from.lerp(to, mid)) {
                    low = mid;
                } else {
                    high = mid;
                }
            }
            enter = high;
            point = from.lerp(to, enter);
            normal = arch.normal(point);
        }
        (normal != Vec3::ZERO).then_some(Impact {
            point,
            normal,
            time: enter,
            glazing: false,
        })
    }
}

struct Arch {
    z: f32,
}

impl Arch {
    const BASE_Y: f32 = 0.779;
    const RISE: f32 = 0.346;
    const HALF_WIDTH: f32 = 0.533;

    fn in_opening(&self, p: Vec3) -> bool {
        let dz = (p.z - self.z) / Self::HALF_WIDTH;
        let dy = ((p.y - Self::BASE_Y) / Self::RISE).max(0.0);
        dz * dz + dy * dy < 1.0
    }

    fn normal(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            0.0,
            -(p.y - Self::BASE_Y).max(0.0) / Self::RISE.powi(2),
            -(p.z - self.z) / Self::HALF_WIDTH.powi(2),
        )
        .normalize_or(Vec3::NEG_Y)
    }
}

struct Pane {
    bottom: [Vec3; 2],
    top: [Vec3; 2],
    outward: Vec3,
}

impl Pane {
    fn trace(&self, from: Vec3, to: Vec3) -> Option<Impact> {
        let edge = (self.bottom[1] - self.bottom[0]).normalize();
        let mut normal = edge.cross(self.top[0] - self.bottom[0]).normalize();
        if normal.dot(self.outward) < 0.0 {
            normal = -normal;
        }
        let start = (from - self.bottom[0]).dot(normal);
        let end = (to - self.bottom[0]).dot(normal);
        if start <= 0.0 || end > 0.0 {
            return None;
        }
        let time = start / (start - end);
        let point = from.lerp(to, time);
        let level = (point.y - self.bottom[0].y) / (self.top[0].y - self.bottom[0].y);
        if !(0.0..=1.0).contains(&level) {
            return None;
        }
        let left = self.bottom[0].lerp(self.top[0], level);
        let right = self.bottom[1].lerp(self.top[1], level);
        if (point - left).dot(edge) < 0.0 || (point - right).dot(edge) > 0.0 {
            return None;
        }
        Some(Impact {
            point,
            normal,
            time,
            glazing: true,
        })
    }
}

// The upper pane outlines are measured from Glass_windshield, the combined
// Glass_L_main/Glass_L_vent and Glass_sliding_rear in the native K10.glb.
const WINDSHIELD: Pane = Pane {
    bottom: [
        Vec3::new(-0.916, 1.525, 0.614),
        Vec3::new(0.916, 1.525, 0.614),
    ],
    top: [
        Vec3::new(-0.839, 2.027, 0.948),
        Vec3::new(0.839, 2.027, 0.948),
    ],
    outward: Vec3::NEG_Z,
};
const REAR_GLASS: Pane = Pane {
    bottom: [
        Vec3::new(-0.808, 1.548, 1.915),
        Vec3::new(0.808, 1.548, 1.915),
    ],
    top: [
        Vec3::new(-0.783, 2.015, 1.884),
        Vec3::new(0.783, 2.015, 1.884),
    ],
    outward: Vec3::Z,
};
const SIDE_GLASS: Pane = Pane {
    bottom: [
        Vec3::new(0.945, 1.536, 0.684),
        Vec3::new(0.945, 1.536, 1.680),
    ],
    top: [
        Vec3::new(0.822, 2.011, 0.914),
        Vec3::new(0.822, 2.011, 1.679),
    ],
    outward: Vec3::X,
};

// Painted panels fit the native fenders, doors, bed, hood, roof and bumper.
// X is across the truck; local Z points aft from the front axle datum.
const SIDES: [Panel; 4] = [
    Panel::new([0.889, 0.735, -0.777], [0.997, 1.526, 0.615], Some(0.0)),
    Panel::new([0.889, 0.735, 0.625], [0.984, 1.530, 1.918], None),
    Panel::new([0.884, 0.735, 1.955], [1.002, 1.548, 4.007], Some(2.9845)),
    Panel::new([0.805, 2.031, 0.942], [0.877, 2.088, 1.908], None),
];

const CENTER: [Panel; 6] = [
    Panel::new([-0.900, 1.500, -0.788], [0.900, 1.562, 0.563], None),
    Panel::new([-0.877, 2.040, 0.942], [0.877, 2.093, 1.908], None),
    Panel::new([-0.952, 0.865, -0.859], [0.952, 0.990, -0.734], None),
    Panel::new([-0.891, 0.99, -0.855], [0.891, 1.499, -0.749], None),
    Panel::new([-0.826, 1.052, 3.970], [0.826, 1.516, 4.032], None),
    Panel::new([-0.635, 1.013, 1.979], [0.635, 1.045, 3.965], None),
];

pub(super) fn trace(from: Vec3, to: Vec3) -> Option<Impact> {
    if from.min(to).cmpgt(Vec3::new(1.003, 2.094, 4.033)).any()
        || from.max(to).cmplt(Vec3::new(-1.003, 0.734, -0.861)).any()
    {
        return None;
    }
    let mut closest: Option<Impact> = None;
    let mut consider = |impact: Impact| {
        if closest.is_none_or(|hit| impact.time < hit.time) {
            closest = Some(impact);
        }
    };
    for panel in CENTER {
        if let Some(impact) = panel.trace(from, to) {
            consider(impact);
        }
    }
    for pane in [WINDSHIELD, REAR_GLASS] {
        if let Some(impact) = pane.trace(from, to) {
            consider(impact);
        }
    }
    for sign in [1.0, -1.0] {
        let mirror = Vec3::new(sign, 1.0, 1.0);
        for panel in SIDES {
            if let Some(mut impact) = panel.trace(from * mirror, to * mirror) {
                impact.point *= mirror;
                impact.normal *= mirror;
                consider(impact);
            }
        }
        if let Some(mut impact) = SIDE_GLASS.trace(from * mirror, to * mirror) {
            impact.point *= mirror;
            impact.normal *= mirror;
            consider(impact);
        }
    }
    closest
}
