//! A bat ray for the game and for its portrait. Its outline is measured on
//! photographs from above (iNaturalist, CC0). In the plan one unit is the
//! width of its disc; its head points along -x.

use crate::coat::smooth;
use crate::flesh::{Body, Vertex};
use crate::gait::{Effort, Pose};
use crate::garibaldi::{along as level, noise};
use crate::shape::{both, cut, egg, join, limb, nets, slope};
use crate::swim::{Stroke, Swimmer};
use crate::wing::{Clay, Held};
use bevy_math::{Quat, Vec3, vec2, vec3};
use std::f32::consts::TAU;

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
    let mut head = egg(m - vec3(0.118, 0.013, 0.0), vec3(0.108, 0.043, 0.080));
    // A blunt snout with a soft lip under it.
    head = join(
        head,
        egg(m - vec3(0.046, -0.010, 0.0), vec3(0.044, 0.021, 0.064)),
        0.030,
    );
    head = join(
        head,
        egg(m - vec3(0.100, 0.018, 0.070), vec3(0.036, 0.021, 0.020)),
        0.022,
    );
    d = join(d, head, 0.026);
    // The big breathing hole behind the eye.
    d = cut(
        d,
        limb(
            m,
            vec3(0.128, 0.020, 0.088),
            vec3(0.158, 0.027, 0.080),
            0.0095,
            0.0070,
        ),
        0.010,
    );
    d = cut(d, egg(m - LOOK, Vec3::splat(BALL * 1.02)), 0.006);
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
    let hole = limb(
        m,
        vec3(0.128, 0.020, 0.088),
        vec3(0.158, 0.027, 0.080),
        0.0080,
        0.0058,
    );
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

/// The width of its disc in millimetres.
const WIDE: f32 = 1050.0;
const MID: Vec3 = vec3(0.30, 0.008, 0.0);
/// Where a wing bends, out from the middle, and the whip, back from the head.
const FOLDS: [f32; 4] = [0.105, 0.21, 0.31, 0.405];
const JOINTS: [f32; 6] = [0.53, 0.68, 0.84, 1.03, 1.24, 1.45];

/// From the plan into the space of a game: ahead is +z, left +x.
fn set(p: Vec3) -> Vec3 {
    vec3(p.z, p.y - MID.y, MID.x - p.x) * WIDE
}

fn unset(p: Vec3) -> Vec3 {
    vec3(MID.x - p.z / WIDE, p.y / WIDE + MID.y, p.x / WIDE)
}

/// The trunk, the folds of the left wing and of the right one, the whip.
fn bones() -> Vec<Vec3> {
    let mut all = vec![set(MID)];
    for side in [1.0f32, -1.0] {
        all.extend(FOLDS.map(|s| set(vec3(0.33, MID.y, s * side))));
    }
    all.extend(JOINTS.map(|x| set(vec3(x, 0.010, 0.0))));
    all
}

/// What a place of the plan hangs on.
fn held(p: Vec3) -> Held {
    let first = |k: usize, lone: usize| if k == 0 { 0 } else { lone + k - 1 } as u8;
    // Between which two of a chain of bones, each spread half way to the next.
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
    // The belly fins and the whip belong to the back, not to the wings.
    let (lone, (a, b, t)) = if p.x > 0.535 || (s < 0.07 && p.x > 0.49) {
        (1 + 2 * FOLDS.len(), chain(&JOINTS, p.x))
    } else if p.z > 0.0 {
        (1, chain(&FOLDS, s))
    } else {
        (1 + FOLDS.len(), chain(&FOLDS, s))
    };
    (
        [first(a, lone), first(b, lone), 0, 0],
        [1.0 - t, t, 0.0, 0.0],
    )
}

/// The body of one for a game, in metres, its middle at nought.
#[must_use]
pub fn grow() -> Body {
    let mut c = Clay::default();
    let shape = |p: Vec3| far(p, 0.0, 0.0034);
    let cell = 0.0052;
    let skin = nets(
        vec3(-0.02, -0.07, -0.52),
        vec3(0.70, 0.09, 0.52),
        cell,
        &shape,
    );
    for &p in &skin.p {
        let n = slope(&shape, p, cell * 0.7);
        let (bones, weights) = held(p);
        c.body.vertices.push(Vertex {
            pos: set(p),
            normal: vec3(n.z, n.y, -n.x).normalize_or(Vec3::Y),
            colour: hide(p, 0.0),
            rough: 0.34,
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
    let way: Vec<Vec3> = (0..=48).map(|i| set(whip(i, 48, 0.0))).collect();
    c.tube(&way, |t| thick(t) * WIDE, vec3(0.042, 0.034, 0.025));
    c.tube(
        &STING.map(set),
        |t| (0.0034 * (1.0 - t) + 0.0003) * WIDE,
        vec3(0.42, 0.36, 0.28),
    );
    for v in &mut c.body.vertices[first..] {
        (v.bones, v.weights) = held(unset(v.pos));
    }
    for side in [1.0f32, -1.0] {
        let at = LOOK * vec3(1.0, 1.0, side);
        let spot = |k: usize| {
            let (turn, rho) = ((k % 25) as f32 / 24.0 * TAU, (k / 25) as f32 / 16.0 * 1.5);
            vec3(
                turn.cos() * rho.sin(),
                turn.sin() * rho.sin(),
                side * rho.cos(),
            )
        };
        let grid: Vec<(Vec3, Vec3)> = (0..25 * 17)
            .map(|k| (set(at + spot(k) * BALL), iris(spot(k))))
            .collect();
        let out = |k: usize| (grid[k].0 - set(at)).normalize_or(Vec3::X * side);
        c.sheet(24, 16, &grid, out, [0.06, 0.0], |_| {
            ([0, 0, 0, 0], [1.0, 0.0, 0.0, 0.0])
        });
    }
    c.done(&bones())
}

/// One that flies through the water on its wings, gliding now and then.
#[derive(Clone, Debug)]
pub struct Ray {
    pub way: Swimmer,
    beat: f32,
    /// How hard its wings work, 0 when it glides.
    work: f32,
}

impl Ray {
    #[must_use]
    pub fn new(at: Vec3, yaw: f32, time: f32) -> Self {
        let stroke = Stroke {
            fast: 2.2,
            slow: 0.65,
            rate: 1.0,
            sweep: 0.0,
            lag: 0.0,
            row: 0.0,
            turn: 0.9,
            rises: false,
        };
        let rest = bones().into_iter().map(|p| p * 0.001).collect();
        Self {
            way: Swimmer::new(stroke, rest, at, yaw, time),
            beat: time.fract(),
            work: 1.0,
        }
    }

    pub fn step(&mut self, dt: f32, place: Vec3, hurry: bool) {
        self.way.step(dt, place, hurry);
        let quick = smooth(0.7, 1.6, self.way.speed / self.way.stroke.slow);
        // When it cruises it rests its wings for a moment after some beats.
        let rest = smooth(0.55, 0.9, (self.way.time * 0.62).sin()) * (1.0 - quick);
        let soft = 1.0 - (-2.2 * dt).exp();
        self.work += (0.55 + 0.45 * quick - 0.45 * rest - self.work) * soft;
        self.beat = (self.beat + dt * (0.42 + 0.62 * quick)).fract();
    }

    #[must_use]
    pub fn pose(&self) -> Pose {
        let Swimmer {
            at,
            yaw,
            tilt,
            bend,
            time,
            ref rest,
            ..
        } = self.way;
        let wave = |late: f32| (self.beat * TAU - late).sin();
        let trunk = Quat::from_rotation_y(yaw)
            * Quat::from_rotation_x(-tilt - 0.05 * self.work * wave(0.9))
            * Quat::from_rotation_z((-0.62 * bend).clamp(-0.6, 0.6));
        let at = at - Vec3::Y * (0.030 * self.work * wave(0.3));
        let mut joints = vec![(trunk, at)];
        for side in [1.0f32, -1.0] {
            let (mut up, mut start) = (trunk, at);
            let mut from = 0;
            for k in 0..FOLDS.len() {
                let bone = 1 + k + if side > 0.0 { 0 } else { FOLDS.len() };
                start += up * (rest[bone] - rest[from]);
                // The tip comes after the shoulder, and higher than it goes low.
                let late = 0.50 * k as f32;
                let lift = self.work * (0.24 * wave(late) + 0.045) + 0.035;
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
        for k in 0..JOINTS.len() {
            let bone = 1 + 2 * FOLDS.len() + k;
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
    fn its_body_is_whole() {
        let ray = Ray::new(Vec3::ZERO, 0.0, 0.0);
        assert_eq!(ray.pose().joints.len(), ray.way.rest.len());
        crate::swim::look_over(&grow(), &ray.pose(), 1.72);
    }
}
