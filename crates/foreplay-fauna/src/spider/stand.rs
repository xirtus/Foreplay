//! How it holds itself: eight feet on the ground, the body hung between them.

use super::{BELLY, BONES, FANG, JAW, PALP, Plan, leg};
use crate::gait::{Effort, Pose};
use bevy_math::{Mat3, Quat, Vec3, vec3};

/// The turn that lays `z` along `way` with `y` as near to `up` as can be.
fn along(way: Vec3, up: Vec3) -> Quat {
    let z = way.normalize_or(Vec3::Z);
    let x = up.cross(z).normalize_or(z.any_orthonormal_vector());
    Quat::from_mat3(&Mat3::from_cols(x, z.cross(x), z))
}

/// What whoever moves it decides. In millimetres.
#[derive(Clone, Copy, Debug)]
pub struct Hold {
    /// The shell: its turn and its middle.
    pub body: (Quat, Vec3),
    /// Where the feet are: four on its left from the front, then its right.
    pub feet: [Vec3; 8],
    /// How far the hind body is lifted, and turned to its left, in radians.
    pub belly: [f32; 2],
    /// Fangs: 0 folded, 1 open.
    pub fangs: f32,
    /// How far each palp is lifted.
    pub palps: [f32; 2],
}

impl Hold {
    /// It stands at ease on `ground`, which gives the height at `x` and `z`.
    #[must_use]
    pub fn at_ease(plan: &Plan, ground: &dyn Fn(f32, f32) -> f32) -> Self {
        let feet: [Vec3; 8] = std::array::from_fn(|i| {
            let [x, z] = plan.legs[i % 4].foot;
            let x = if i < 4 { x } else { -x };
            vec3(x, ground(x, z), z)
        });
        let mean = feet.iter().map(|f| f.y).sum::<f32>() / 8.0;
        Self {
            body: (Quat::IDENTITY, vec3(0.0, mean + plan.high, 0.0)),
            feet,
            belly: [0.0; 2],
            fangs: 0.0,
            palps: [0.0; 2],
        }
    }
}

impl Plan {
    /// Every bone for a hold: its turn, and where it starts.
    #[must_use]
    pub fn stand(&self, h: &Hold) -> Vec<(Quat, Vec3)> {
        let mut all = vec![h.body; BONES];
        let (q, mid) = h.body;
        let set = |v: Vec3| mid + q * v;
        all[BELLY] = (
            q * Quat::from_rotation_y(h.belly[1]) * Quat::from_rotation_x(self.tilt + h.belly[0]),
            set(Vec3::from(self.waist)),
        );
        for (i, side) in [1.0f32, -1.0].into_iter().enumerate() {
            let flip = vec3(side, 1.0, 1.0);
            let (root, way, size, _) = self.jaw;
            let way = Vec3::from(way) * flip;
            // Its upper side looks ahead.
            let ahead = if way.y < -0.7 { Vec3::Z } else { Vec3::Y };
            let turn = q * along(way + vec3(0.12 * side * h.fangs, 0.0, 0.0), ahead);
            let at = set(Vec3::from(root) * flip);
            all[JAW + i] = (turn, at);
            all[FANG + i] = (
                turn * Quat::from_rotation_x(1.45 * h.fangs),
                at + turn * vec3(0.0, -0.45 * size.high, 0.93 * size.long),
            );
            // The palps reach ahead and hang down.
            let (root, links) = self.palp;
            let lift = h.palps[i];
            let ways = [
                vec3(0.20 * side, 0.50 + lift, 0.80),
                vec3(0.05 * side, 0.02 + lift, 1.00),
                vec3(-0.06 * side, -0.75 + lift, 0.75),
                vec3(-0.12 * side, -1.10 + lift, 0.40),
            ];
            let hip = vec3(0.32 * side, -0.10, 0.95).normalize();
            let mut at = set(Vec3::from(root) * flip + hip * links[0].long);
            for k in 0..4 {
                let turn = q * along(ways[k], Vec3::Y);
                all[PALP + 4 * i + k] = (turn, at);
                at += turn * Vec3::Z * links[k + 1].long;
            }
            for (k, l) in self.legs.iter().enumerate() {
                let b = leg(k, i);
                let root = set(Vec3::from(l.root) * flip);
                let up = q * Vec3::Y;
                // It treads on the pad, half a foot's height below its middle.
                let foot = h.feet[4 * i + k] + up * l.links[5].high;
                // The hip points where the leg goes, and only part of the way.
                let out = foot - root;
                let out = out - up * out.dot(up);
                let own = q * (vec3(l.root[0], 0.0, l.root[2]) * flip).normalize_or(Vec3::X);
                let hip = (out.normalize_or(own) + own * 0.8).normalize() - up * 0.12;
                let turn = along(hip, up);
                all[b] = (turn, root);
                let knee = root + turn * Vec3::Z * l.links[0].long;
                self.reach(
                    &mut all[b + 1..b + 6],
                    l.links.map(|l| l.long),
                    knee,
                    foot,
                    up,
                );
            }
        }
        all
    }

    /// Thigh to foot from `root` to `end`: all joints bend in one plane, each
    /// its own share, just as far as the way is short.
    fn reach(&self, out: &mut [(Quat, Vec3)], long: [f32; 6], root: Vec3, end: Vec3, up: Vec3) {
        let far = end - root;
        let flat = (far - up * far.dot(up)).normalize_or(up.any_orthonormal_vector());
        let turns = [
            0.0,
            self.bends[0],
            self.bends[1],
            self.bends[2],
            self.bends[3],
        ];
        // The end of the chain for a bend, along and up, its thigh level.
        let chain = |k: f32| {
            let (mut x, mut y) = (0.0f32, 0.0f32);
            for (l, a) in long[1..].iter().zip(turns) {
                x += l * (a * k).cos();
                y -= l * (a * k).sin();
            }
            (x, y)
        };
        let want = far.length();
        let (mut a, mut b) = (0.02f32, 2.1f32);
        for _ in 0..24 {
            let m = 0.5 * (a + b);
            let (x, y) = chain(m);
            if x.hypot(y) > want {
                a = m;
            } else {
                b = m;
            }
        }
        let k = 0.5 * (a + b);
        let (x, y) = chain(k);
        let lift = far.dot(up).atan2(far.dot(flat)) - y.atan2(x);
        let mut at = root;
        for ((o, l), a) in out.iter_mut().zip(&long[1..]).zip(turns) {
            let (s, c) = (lift - a * k).sin_cos();
            let way = flat * c + up * s;
            // Its back is the outer side of the bend.
            let turn = along(way, up * c - flat * s);
            *o = (turn, at);
            at += way * l;
        }
    }

    /// The bones of [`Plan::grow`] for a hold, in metres.
    #[must_use]
    pub fn pose(&self, h: &Hold) -> Pose {
        Pose {
            joints: self
                .stand(h)
                .into_iter()
                .map(|(q, p)| (q, p * 0.001))
                .collect(),
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}
