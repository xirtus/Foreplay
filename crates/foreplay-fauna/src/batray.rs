//! A bat ray for the game and for its portrait. Its outline is measured on
//! photographs from above (iNaturalist, CC0). In the plan one unit is the
//! width of its disc; its head points along -x.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::garibaldi::{along as level, noise};
use crate::lids::Orbit;
use crate::shape::{both, cut, egg, join, limb, nets, slope};
use crate::swim::{Stroke, Swimmer};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use std::f32::consts::TAU;

/// What makes one kind of ray: its shape, its colours and how it flies. In
/// the plan of each one unit is the width of its disc and ahead is -x.
pub struct Kind {
    /// The width of its disc in millimetres.
    pub wide: f32,
    /// The middle of its trunk.
    pub mid: Vec3,
    /// Where a wing bends, back from the head and out from the middle, and
    /// the whip, back from the head.
    pub hinge: f32,
    pub folds: [f32; 4],
    pub joints: [f32; 6],
    /// Behind this everything hangs on the whip, and near the middle behind
    /// that: what belongs to the back and not to the wings.
    pub tail: [f32; 2],
    pub who: AnimalEye,
    pub look: Vec3,
    pub ball: f32,
    /// Share of the ball its cornea takes, and where the left one looks.
    pub clear: f32,
    pub gaze: Vec3,
    /// Front and rear edge of the disc, so far out from its middle.
    pub edges: fn(f32) -> [f32; 2],
    /// Height of the wings at `x`, `s` out, raised by `up`.
    pub lift: fn(f32, f32, f32) -> f32,
    /// How far from its skin, its wings raised by `up` and no thinner than
    /// twice `rim`.
    pub far: fn(Vec3, f32, f32) -> f32,
    /// Colour of its hide.
    pub hide: fn(Vec3, f32) -> Vec3,
    /// What holds it with its wings level.
    pub bounds: [Vec3; 2],
    /// The middle of its whip from root to end, how thick it is, its colour.
    pub whip: fn(usize, usize, f32) -> Vec3,
    pub thick: fn(f32) -> f32,
    pub cord: Vec3,
    /// How dull its hide is.
    pub rough: f32,
    pub sting: Option<[Vec3; 3]>,
    pub stroke: Stroke,
    /// Beats a second when it cruises, and how many more when it hurries.
    pub beat: [f32; 2],
    /// How far each fold of a wing swings.
    pub swing: f32,
}

pub static BAT_RAY: Kind = Kind {
    wide: 1050.0,
    mid: vec3(0.30, 0.008, 0.0),
    hinge: 0.33,
    folds: [0.105, 0.21, 0.31, 0.405],
    joints: [0.53, 0.68, 0.84, 1.03, 1.24, 1.45],
    tail: [0.535, 0.49],
    who: AnimalEye::BatRay,
    look: LOOK,
    ball: BALL,
    clear: 0.76,
    gaze: vec3(-0.10, 0.10, 1.0),
    edges,
    lift,
    far,
    hide,
    bounds: [vec3(-0.02, -0.07, -0.52), vec3(0.70, 0.09, 0.52)],
    whip,
    thick,
    cord: vec3(0.042, 0.034, 0.025),
    rough: 0.34,
    sting: Some(STING),
    stroke: Stroke {
        fast: 2.2,
        slow: 0.65,
        rate: 1.0,
        sweep: 0.0,
        lag: 0.0,
        row: 0.0,
        turn: 0.9,
        rises: false,
    },
    beat: [0.42, 0.62],
    swing: 0.24,
};

/// Front and rear edge of the disc, by the way out from its middle.
const LEAD: &[[f32; 2]] = &[
    [0.0, 0.070],
    [0.06, 0.092],
    [0.10, 0.120],
    [0.16, 0.146],
    [0.25, 0.196],
    [0.35, 0.262],
    [0.43, 0.326],
    [0.47, 0.366],
    [0.492, 0.402],
    [0.50, 0.440],
];
const TRAIL: &[[f32; 2]] = &[
    [0.0, 0.560],
    [0.05, 0.548],
    [0.10, 0.520],
    [0.16, 0.480],
    [0.25, 0.436],
    [0.35, 0.418],
    [0.43, 0.424],
    [0.47, 0.436],
    [0.492, 0.446],
    [0.50, 0.448],
];

pub const LOOK: Vec3 = vec3(0.092, 0.019, 0.0835);
pub const BALL: f32 = 0.0125;
/// The breathing hole from front to rear.
const HOLE: [Vec3; 2] = [vec3(0.133, 0.019, 0.0900), vec3(0.176, 0.0285, 0.0800)];

/// Front and rear edge of the disc, `s` out from its middle.
#[must_use]
pub fn edges(s: f32) -> [f32; 2] {
    [level(LEAD, s), level(TRAIL, s)]
}

/// Height of the wings, raised by `up`: tips high, rear edge trailing after.
#[must_use]
pub fn lift(x: f32, s: f32, up: f32) -> f32 {
    let s2 = s * s;
    up * (0.98 * s2 - 0.80 * s2 * s2 - 1.05 * s2 * (x - 0.33))
        + 0.010 * (s * 26.0 - x * 9.0).sin() * smooth(0.16, 0.40, s) * smooth(0.25, 0.44, x)
}

fn wing(m: Vec3, up: f32, rim: f32) -> f32 {
    let s = m.z.min(0.5);
    let (a, b) = (level(LEAD, s), level(TRAIL, s));
    let q = (m.y - lift(m.x, s, up)).abs();
    let u = ((m.x - a) / (b - a).max(0.004)).clamp(0.0, 1.0);
    let thick = 0.030 * (1.0 - s / 0.5).max(0.0).powf(0.85) + 0.0035;
    let h = (thick * 1.75 * u.sqrt() * (1.0 - u).powf(0.75)).max(rim);
    let out = (a - m.x).max(m.x - b).max(m.z - 0.5);
    // Along a steep wing the way through is shorter than the way up.
    let steep = 1.0 / (1.0 + (1.9 * s * up).powi(2)).sqrt();
    if out > 0.0 {
        0.8 * vec2(out, (q - 0.85 * rim).max(0.0) * steep).length()
    } else {
        0.85 * (q - h) * steep
    }
}

/// How far from its skin, its wings raised by `up` and no thinner than twice
/// `rim`.
#[must_use]
pub fn far(p: Vec3, up: f32, rim: f32) -> f32 {
    let m = both(p);
    let mut d = wing(m, up, rim);
    d = join(
        d,
        egg(m - vec3(0.315, 0.010, 0.0), vec3(0.245, 0.046, 0.090)),
        0.075,
    );
    // A high round skull, and under it the shovel of its snout: a lip of two
    // lobes with a furrow above.
    let mut head = egg(m - vec3(0.138, 0.018, 0.0), vec3(0.090, 0.048, 0.080));
    let lobes = egg(m - vec3(0.058, -0.013, 0.027), vec3(0.047, 0.0135, 0.043));
    head = join(head, lobes, 0.017);
    // Brows over the eyes, which look out to the sides.
    head = join(
        head,
        egg(m - vec3(0.100, 0.0285, 0.0720), vec3(0.036, 0.0130, 0.0175)),
        0.014,
    );
    head = join(
        head,
        egg(m - vec3(0.098, 0.010, 0.0690), vec3(0.034, 0.0200, 0.0165)),
        0.018,
    );
    d = join(d, head, 0.022);
    // The big breathing hole behind the eye.
    d = cut(d, limb(m, HOLE[0], HOLE[1], 0.0125, 0.0080), 0.009);
    d = cut(d, egg(m - LOOK, Vec3::splat(BALL * 1.02)), 0.003);
    // Shoulders of muscle along the back.
    d = join(
        d,
        limb(
            m,
            vec3(0.22, 0.034, 0.055),
            vec3(0.44, 0.018, 0.045),
            0.018,
            0.010,
        ),
        0.05,
    );
    // Belly fins, the root of the tail and the little fin on it.
    d = join(
        d,
        egg(m - vec3(0.575, -0.004, 0.052), vec3(0.058, 0.0055, 0.036)),
        0.016,
    );
    d = join(
        d,
        limb(
            p,
            vec3(0.50, 0.006, 0.0),
            vec3(0.68, 0.010, 0.0),
            0.022,
            0.0085,
        ),
        0.03,
    );
    let lean = vec3(m.x - 0.612 - 0.7 * (m.y - 0.02), m.y - 0.024, m.z);
    join(d, egg(lean, vec3(0.022, 0.024, 0.0045)), 0.008)
}

/// Colour of its hide: dark above, white below, with a sharp border.
#[must_use]
pub fn hide(p: Vec3, up: f32) -> Vec3 {
    let m = both(p);
    let mid = lift(m.x, m.z.min(0.5), up) - 0.012 * smooth(0.16, 0.06, m.z);
    let under = smooth(
        0.004,
        -0.004,
        m.y - mid + 0.0015 * noise(vec2(m.x, p.z) * 60.0),
    );
    let q = vec2(p.x, p.z);
    let blot = noise(q * 9.0) + 0.6 * noise(q * 23.0) + 0.4 * noise(q * 61.0);
    let mut c = vec3(0.046, 0.037, 0.027) * (1.0 + 0.26 * blot);
    // Paler flecks and the scratches of a long life.
    c = c.lerp(
        vec3(0.115, 0.098, 0.072),
        0.45 * smooth(0.55, 1.1, noise(q * 140.0) + 0.5 * noise(q * 47.0)),
    );
    c = c.lerp(
        vec3(0.20, 0.165, 0.13),
        0.45 * smooth(0.020, 0.0, m.x - level(LEAD, m.z.min(0.5))) * smooth(0.12, 0.2, m.z),
    );
    c = c.lerp(vec3(0.62, 0.575, 0.53) * (1.0 + 0.06 * blot), under);
    let hole = limb(m, HOLE[0], HOLE[1], 0.0105, 0.0064);
    c = c.lerp(vec3(0.022, 0.014, 0.012), smooth(0.003, -0.001, hole));
    c
}

/// Colour of an eye in the direction `d` from its middle.
#[must_use]
pub fn iris(d: Vec3) -> Vec3 {
    let q = vec2(d.x, d.y - 0.10);
    let slit = vec2(q.x / 0.50, (q.y + 0.18 * q.x * q.x) / 0.17).length();
    let gold = vec3(0.16, 0.125, 0.060) * (0.8 + 0.4 * noise(q * 14.0));
    gold.lerp(Vec3::splat(0.005), smooth(1.12, 0.92, slit))
        .lerp(vec3(0.022, 0.018, 0.013), smooth(0.66, 0.80, q.length()))
}

/// The middle of its whip, twice as long as its body, from root to end.
#[must_use]
pub fn whip(i: usize, n: usize, sway: f32) -> Vec3 {
    let t = i as f32 / n as f32;
    vec3(
        0.655 + 0.98 * t,
        0.010 + 0.05 * sway * t * t,
        0.055 * sway * t * (t * 5.2).sin(),
    )
}
/// How thick the whip is there.
#[must_use]
pub fn thick(t: f32) -> f32 {
    0.0092 * (1.0 - t).powf(0.75) + 0.0011
}
/// The sting on its root.
pub const STING: [Vec3; 3] = [
    vec3(0.650, 0.016, 0.0),
    vec3(0.690, 0.022, 0.001),
    vec3(0.735, 0.022, 0.002),
];

/// The body of a bat ray for a game, in metres, its middle at nought.
#[must_use]
pub fn grow() -> Body {
    BAT_RAY.grow()
}

impl Kind {
    /// From the plan into the space of a game: ahead is +z, left +x.
    fn set(&self, p: Vec3) -> Vec3 {
        vec3(p.z, p.y - self.mid.y, self.mid.x - p.x) * self.wide
    }

    fn unset(&self, p: Vec3) -> Vec3 {
        let p = p / self.wide;
        vec3(self.mid.x - p.z, p.y + self.mid.y, p.x)
    }

    /// The trunk, the folds of the left wing and of the right one, the whip.
    fn bones(&self) -> Vec<Vec3> {
        let mut all = vec![self.set(self.mid)];
        for side in [1.0f32, -1.0] {
            all.extend(
                self.folds
                    .map(|s| self.set(vec3(self.hinge, self.mid.y, s * side))),
            );
        }
        let high = (self.whip)(0, 48, 0.0).y;
        all.extend(self.joints.map(|x| self.set(vec3(x, high, 0.0))));
        all
    }

    /// What a place of the plan hangs on.
    fn held(&self, p: Vec3) -> Held {
        let first = |k: usize, lone: usize| if k == 0 { 0 } else { lone + k - 1 } as u8;
        // Between which two of a chain of bones, each spread half way to the
        // next.
        let chain = |at: &[f32], x: f32| {
            let k = at.iter().filter(|&&s| x > s).count();
            let gap = |k: usize| {
                let a = if k == 0 { at[0] - 0.09 } else { at[k - 1] };
                0.5 * (a + at[k])
            };
            if k < at.len() && x > gap(k) {
                return (k, k + 1, smooth(gap(k), 2.0 * at[k] - gap(k), x));
            }
            if k > 0 {
                let t = smooth(gap(k - 1), 2.0 * at[k - 1] - gap(k - 1), x);
                return (k - 1, k, t);
            }
            (0, 0, 0.0)
        };
        let s = p.z.abs();
        let count = self.folds.len();
        // The belly fins and the whip belong to the back, not to the wings.
        let (lone, (a, b, t)) = if p.x > self.tail[0] || (s < 0.07 && p.x > self.tail[1]) {
            (1 + 2 * count, chain(&self.joints, p.x))
        } else if p.z > 0.0 {
            (1, chain(&self.folds, s))
        } else {
            (1 + count, chain(&self.folds, s))
        };
        (
            [first(a, lone), first(b, lone), 0, 0],
            [1.0 - t, t, 0.0, 0.0],
        )
    }

    /// The body of one for a game, in metres, its middle at nought.
    #[must_use]
    pub fn grow(&self) -> Body {
        let mut c = Clay::default();
        let shape = |p: Vec3| (self.far)(p, 0.0, 0.0034);
        let cell = 0.0052;
        let skin = nets(self.bounds[0], self.bounds[1], cell, &shape);
        for &p in &skin.p {
            let n = slope(&shape, p, cell * 0.7);
            let (bones, weights) = self.held(p);
            c.body.vertices.push(Vertex {
                pos: self.set(p),
                normal: vec3(n.z, n.y, -n.x).normalize_or(Vec3::Y),
                colour: (self.hide)(p, 0.0),
                rough: self.rough,
                hair: 0.0,
                grain: Vec3::NEG_Z,
                loose: 0.0,
                bones,
                weights,
            });
        }
        let faces = skin.tris.iter().flat_map(|t| t.map(|i| i as u32));
        c.body.indices.extend(faces);
        let first = c.body.vertices.len();
        let way: Vec<Vec3> = (0..=48)
            .map(|i| self.set((self.whip)(i, 48, 0.0)))
            .collect();
        c.tube(&way, |t| (self.thick)(t) * self.wide, self.cord);
        if let Some(sting) = self.sting {
            c.tube(
                &sting.map(|p| self.set(p)),
                |t| (0.0034 * (1.0 - t) + 0.0003) * self.wide,
                vec3(0.42, 0.36, 0.28),
            );
        }
        for v in &mut c.body.vertices[first..] {
            (v.bones, v.weights) = self.held(self.unset(v.pos));
        }
        for side in [1.0f32, -1.0] {
            let turn = vec3(1.0, 1.0, side);
            let at = self.look * turn;
            let gaze = (self.gaze * turn).normalize() * self.ball;
            let far = |d: Vec3| self.set(at + d) - self.set(at);
            Orbit {
                who: self.who,
                bone: 0,
                at: self.set(at),
                gaze: far(gaze),
                nose: far(Vec3::NEG_X),
                clear: self.clear,
                open: vec2(0.90, 0.78),
                oval: true,
                reach: 0.80,
                dark: 0.16,
                edge: Vec3::splat(0.012),
            }
            .fit(&mut c);
        }
        c.done(&self.bones())
    }

    /// One of them that swims.
    #[must_use]
    pub fn swimmer(&'static self, at: Vec3, yaw: f32, time: f32) -> Ray {
        let rest = self.bones().into_iter().map(|p| p * 0.001).collect();
        Ray {
            kind: self,
            way: Swimmer::new(self.stroke, rest, at, yaw, time),
            beat: time.fract(),
            work: 1.0,
        }
    }
}

/// One that flies through the water on its wings, gliding now and then.
#[derive(Clone)]
pub struct Ray {
    kind: &'static Kind,
    pub way: Swimmer,
    beat: f32,
    /// How hard its wings work, 0 when it glides.
    work: f32,
}

impl std::fmt::Debug for Ray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ray").field("way", &self.way).field("beat", &self.beat).field("work", &self.work).finish_non_exhaustive()
    }
}

impl Ray {
    /// A bat ray.
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        BAT_RAY.swimmer(at, yaw, time)
    }

    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        self.way.step(dt, place, hurry);
        let quick = smooth(0.7, 1.6, self.way.speed / self.way.stroke.slow);
        // When it cruises it rests its wings for a moment after some beats.
        let rest = smooth(0.55, 0.9, (self.way.time * 0.62).sin()) * (1.0 - quick);
        let soft = 1.0 - (-2.2 * dt).exp();
        self.work += (0.55 + 0.45 * quick - 0.45 * rest - self.work) * soft;
        self.beat = (self.beat + dt * (self.kind.beat[0] + self.kind.beat[1] * quick)).fract();
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let Swimmer {
            at,
            yaw,
            tilt,
            lies: bend,
            time,
            ref rest,
            ..
        } = self.way;
        let wave = |late: f32| (self.beat * TAU - late).sin();
        let count = self.kind.folds.len();
        let large = self.kind.wide / BAT_RAY.wide;
        let trunk = Quat::from_rotation_y(yaw)
            * Quat::from_rotation_x(-tilt - 0.05 * self.work * wave(0.9))
            * Quat::from_rotation_z((-0.62 * bend).clamp(-0.6, 0.6));
        let at = at - Vec3::Y * (0.030 * large * self.work * wave(0.3));
        let mut joints = vec![(trunk, at)];
        for side in [1.0f32, -1.0] {
            let (mut up, mut start) = (trunk, at);
            let mut from = 0;
            for k in 0..count {
                let bone = 1 + k + if side > 0.0 { 0 } else { count };
                start += up * (rest[bone] - rest[from]);
                // The tip comes after the shoulder, and higher than it goes low.
                let late = 0.50 * k as f32;
                let lift = self.work * (self.kind.swing * wave(late) + 0.045) + 0.035;
                // The rear edge follows the front one.
                let twist = 0.10 * self.work * wave(late + 1.45);
                up = (up * Quat::from_rotation_z(side * lift) * Quat::from_rotation_x(twist))
                    .normalize();
                joints.push((up, start));
                from = bone;
            }
        }
        let (mut up, mut start) = (trunk, at);
        let mut from = 0;
        for k in 0..self.kind.joints.len() {
            let bone = 1 + 2 * count + k;
            start += up * (rest[bone] - rest[from]);
            let late = 0.7 * k as f32;
            let sway = 0.035 * (time * 1.1 - late).sin() - 0.10 * bend;
            let nod = 0.030 * self.work * wave(late + 0.6);
            up = (up * Quat::from_rotation_y(sway) * Quat::from_rotation_x(nod)).normalize();
            joints.push((up, start));
            from = bone;
        }
        Pose {
            joints,
            stream: Vec3::ZERO,
            effort: Effort::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manta::MANTA;
    use crate::stingray::STINGRAY;

    #[test]
    fn it_flies_to_its_places() {
        let mut ray = Ray::new(vec3(1.0, 0.0, 1.0), 2.0, 0.3);
        for place in [vec3(9.0, 1.0, 0.0), vec3(-6.0, -1.0, -8.0)] {
            let mut near = f32::MAX;
            for i in 0..60 * 60 {
                let was = ray.pose().joints;
                ray.step(1.0 / 60.0, place, i < 600);
                for (a, b) in was.iter().zip(ray.pose().joints) {
                    assert!(b.1.is_finite() && a.1.distance(b.1) < 0.12, "it jumped");
                }
                near = near.min(ray.way.at.distance(place));
            }
            assert!(near < 0.8, "{near} m from its place");
        }
    }

    #[test]
    fn a_manta_flies_on() {
        let mut ray = MANTA.swimmer(vec3(1.0, 0.0, 1.0), 2.0, 0.3);
        crate::swim::look_over(&MANTA.grow(), &ray.pose(), 4.4);
        let place = vec3(30.0, 2.0, 0.0);
        let mut near = f32::MAX;
        for i in 0..60 * 70 {
            let was = ray.pose().joints;
            ray.step(1.0 / 60.0, place, i < 600);
            for (a, b) in was.iter().zip(ray.pose().joints) {
                assert!(b.1.is_finite() && a.1.distance(b.1) < 0.25, "it jumped");
            }
            near = near.min(ray.way.at.distance(place));
        }
        assert!(near < 3.0, "{near} m from its place");
    }

    #[test]
    fn its_body_is_whole() {
        let ray = Ray::new(Vec3::ZERO, 0.0, 0.0);
        assert_eq!(ray.pose().joints.len(), ray.way.rest.len());
        crate::swim::look_over(&grow(), &ray.pose(), 1.72);
        let ray = STINGRAY.swimmer(Vec3::ZERO, 0.0, 0.0);
        crate::swim::look_over(&STINGRAY.grow(), &ray.pose(), 2.5);
    }
}
