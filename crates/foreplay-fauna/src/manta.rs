//! The giant manta, on the plan of the bat ray: wings twice as wide as its
//! body is long, a mouth across the whole front of its head, and two fins
//! rolled up beside it like horns. Measured on photographs (iNaturalist,
//! looked at only). One unit is the width of its disc; ahead is -x.

use crate::batray::{Goes, Kind, lidded};
use crate::coat::smooth;
use crate::garibaldi::{along as level, noise};
use crate::shape::{both, cut, egg, join, limb};
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;
use foreplay_motion::animal::fins;

/// Front and rear edge of the disc, by the way out from its middle.
const LEAD: &[[f32; 2]] = &[
    [0.0, 0.030],
    [0.10, 0.034],
    [0.128, 0.050],
    [0.146, 0.069],
    [0.170, 0.084],
    [0.208, 0.103],
    [0.291, 0.138],
    [0.374, 0.186],
    [0.443, 0.236],
    [0.477, 0.265],
    [0.492, 0.279],
    [0.500, 0.290],
];
const TRAIL: &[[f32; 2]] = &[
    [0.0, 0.436],
    [0.015, 0.434],
    [0.043, 0.412],
    [0.098, 0.379],
    [0.167, 0.327],
    [0.236, 0.292],
    [0.319, 0.269],
    [0.401, 0.264],
    [0.457, 0.274],
    [0.492, 0.288],
    [0.500, 0.293],
];
const LOOK: Vec3 = vec3(0.030, 0.003, 0.1270);
const BALL: f32 = 0.0108;

/// The middle of a rolled horn, from the root to the tip.
const HORN: [Vec3; 2] = [vec3(0.020, -0.0080, 0.1010), vec3(-0.094, -0.0170, 0.0880)];

pub static MANTA: Kind = Kind {
    wide: 4_600.0,
    mid: vec3(0.20, -0.004, 0.0),
    hinge: 0.20,
    folds: [0.150, 0.235, 0.325, 0.415],
    joints: [0.40, 0.47, 0.54, 0.62, 0.70, 0.79],
    tail: [0.440, 0.390],
    who: AnimalEye::Manta,
    look: LOOK,
    ball: BALL,
    clear: 0.80,
    gaze: vec3(-0.35, 0.02, 1.0),
    edges,
    lift,
    far,
    hide,
    bounds: [vec3(-0.10, -0.10, -0.52), vec3(0.53, 0.09, 0.52)],
    whip,
    thick,
    rough: 0.52,
    cord: vec3(0.014, 0.014, 0.016),
    sting: None,
    stroke: Stroke {
        fast: 4.2,
        slow: 1.0,
        rate: 1.0,
        sweep: 0.0,
        lag: 0.0,
        row: 0.0,
        turn: 0.55,
        rises: false,
    },
    goes: Goes::Wings(&fins::MANTA),
};

fn edges(s: f32) -> [f32; 2] {
    [level(LEAD, s), level(TRAIL, s)]
}

/// Height of the wings, raised by `up`: they curl upward at the tips.
fn lift(x: f32, s: f32, up: f32) -> f32 {
    let s2 = s * s;
    up * (0.75 * s2 + 0.95 * s2 * s2 - 0.90 * s2 * (x - 0.24))
        + 0.004 * (s * 23.0 - x * 8.0).sin() * smooth(0.18, 0.40, s) * smooth(0.18, 0.30, x)
}

fn wing(m: Vec3, up: f32, rim: f32) -> f32 {
    let s = m.z.min(0.5);
    let [a, b] = edges(s);
    let q = (m.y - lift(m.x, s, up)).abs();
    let u = ((m.x - a) / (b - a).max(0.004)).clamp(0.0, 1.0);
    let thick = 0.034 * (1.0 - s / 0.5).max(0.0).powf(0.95) + 0.0034;
    let h = (thick * 1.70 * u.sqrt() * (1.0 - u).powf(0.70)).max(rim);
    let out = (a - m.x).max(m.x - b).max(m.z - 0.5);
    let steep = 1.0 / (1.0 + (2.7 * s * up).powi(2)).sqrt();
    if out > 0.0 {
        0.8 * vec2(out, (q - 0.85 * rim).max(0.0) * steep).length()
    } else {
        0.85 * (q - h) * steep
    }
}

/// How high its lips meet, so far out from the middle.
fn lips(z: f32) -> f32 {
    0.0040 - 0.0165 * (z / 0.086).min(1.1).powi(2)
}

/// The mouth, all but shut: a slit bowed upwards from corner to corner of the
/// head, `half` as high.
fn mouth(m: Vec3, half: f32) -> f32 {
    let line = lips(m.z);
    let ends = half * smooth(0.090, 0.060, m.z);
    let off = 0.9 * ((m.y - line).abs() - ends);
    off.max(m.z - 0.088).max(m.x - 0.040)
}

/// How far from a gill slit on the belly, along the body, and how deep it is.
fn slits(m: Vec3) -> (f32, f32) {
    let mut near = (1.0f32, 0.0f32);
    for k in 0..5 {
        let k = k as f32;
        let t = (m.z - 0.054 - 0.0015 * k) / (0.064 - 0.0055 * k);
        let line = 0.112 + 0.0325 * k + 0.014 * t.clamp(0.0, 1.0).powi(2);
        let there = smooth(-0.04, 0.10, t) * smooth(1.04, 0.90, t);
        // The edge before it lies over the one behind like a tile.
        let off = m.x - line;
        if there > 0.0 && off.abs() < near.0.abs() {
            near = (off, there);
        }
    }
    near
}

/// How far from its skin, its wings raised by `up` and no thinner than twice
/// `rim`.
fn far(p: Vec3, up: f32, rim: f32) -> f32 {
    let m = both(p);
    let mut d = wing(m, up, rim);
    d = join(
        d,
        egg(m - vec3(0.205, -0.012, 0.0), vec3(0.205, 0.054, 0.135)),
        0.075,
    );
    // A head as broad as the body, square in front.
    let mut head = egg(m - vec3(0.066, -0.009, 0.0), vec3(0.078, 0.046, 0.122));
    head = join(
        head,
        limb(
            m,
            vec3(0.022, -0.001, 0.0),
            vec3(0.026, -0.003, 0.092),
            0.0290,
            0.0270,
        ),
        0.016,
    );
    head = join(
        head,
        egg(m - vec3(0.034, 0.001, 0.110), vec3(0.036, 0.026, 0.0205)),
        0.020,
    );
    // The lower jaw, a flat bow.
    head = join(
        head,
        egg(m - vec3(0.058, -0.030, 0.0), vec3(0.058, 0.021, 0.092)),
        0.022,
    );
    d = join(d, head, 0.034);
    d = cut(
        d,
        mouth(m, if rim > 0.003 { 0.0050 } else { 0.0014 }),
        0.004,
    );
    // The horns: broad thin fins rolled up to tubes, open in front and with a
    // seam along the outer side.
    let squeeze = vec3(1.0, 0.56, 1.0);
    let far = |m: Vec3, to: Vec3, r: [f32; 2]| {
        limb(m * squeeze, HORN[0] * squeeze, to * squeeze, r[0], r[1])
    };
    // They bend towards each other and droop a little.
    let along = ((HORN[0].x - m.x) / (HORN[0].x - HORN[1].x)).clamp(0.0, 1.2);
    let bend = along * (1.0 - along);
    let m = m - vec3(0.0, 0.010, 0.016) * bend;
    let horn = far(m, HORN[1], [0.0160, 0.0080]);
    let horn = if rim > 0.003 {
        horn
    } else {
        let inner = HORN[1] + (HORN[1] - HORN[0]) * 0.25;
        let hollow = far(m, inner, [0.0098, 0.0034]);
        // The tip is cut off aslant, the upper edge ahead.
        let end = -0.0840 - 0.95 * (m.y - HORN[1].y);
        let hollow = hollow.max(m.x + 0.012);
        // The fin's edge lies over its own root: a furrow along the roll.
        let edge = limb(
            m,
            HORN[0] + vec3(0.0, -0.010, 0.0165),
            HORN[1] + vec3(-0.012, 0.006, 0.0085),
            0.0014,
            0.0010,
        );
        cut(cut(horn, edge, 0.002).max(end - m.x), hollow, 0.0015)
    };
    d = join(d, horn, 0.012);
    let m = both(p);
    d = lidded(d, m, &MANTA, rim);
    // Shoulders of muscle along the back.
    d = join(
        d,
        limb(
            m,
            vec3(0.13, 0.022, 0.060),
            vec3(0.31, 0.008, 0.040),
            0.016,
            0.008,
        ),
        0.05,
    );
    // Belly fins, the root of the tail and the little fin on it.
    d = join(
        d,
        egg(m - vec3(0.420, -0.004, 0.030), vec3(0.034, 0.0046, 0.019)),
        0.010,
    );
    d = join(
        d,
        limb(
            p,
            vec3(0.350, 0.002, 0.0),
            vec3(0.500, 0.006, 0.0),
            0.0135,
            0.0044,
        ),
        0.022,
    );
    let lean = vec3(m.x - 0.392 - 0.75 * (m.y - 0.012), m.y - 0.018, m.z);
    d = join(d, egg(lean, vec3(0.019, 0.0180, 0.0036)), 0.007);
    if m.y < -0.012 && m.x < 0.30 {
        let (off, there) = slits(m);
        let step = if off < 0.0 {
            smooth(-0.0070, 0.0, off) * -0.0016
        } else {
            0.0030 * smooth(0.0110, 0.0008, off)
        };
        d += there * step * smooth(-0.012, -0.022, m.y);
    }
    d
}

/// Colour of its hide: black with white shoulders above, white below.
fn hide(p: Vec3, up: f32) -> Vec3 {
    let m = both(p);
    let s = m.z.min(0.5);
    let [a, b] = edges(s);
    let q = vec2(p.x, p.z);
    let blot = noise(q * 9.0) + 0.6 * noise(q * 23.0) + 0.4 * noise(q * 61.0);
    let frayed = noise(q * 38.0) + 0.6 * noise(q * 95.0) + 0.3 * noise(q * 240.0);
    let white = vec3(0.60, 0.595, 0.575) * (1.0 + 0.05 * blot);
    let black = vec3(0.0135, 0.0135, 0.0150) * (1.0 + 0.30 * blot);
    // Above.
    let far = |a: Vec2, b: Vec2| {
        let w = vec2(m.x, m.z) - a;
        let v = b - a;
        (w - v * (w.dot(v) / v.length_squared()).clamp(0.0, 1.0)).length()
    };
    let patch = (far(vec2(0.066, 0.108), vec2(0.056, 0.052)) - 0.021)
        .min(far(vec2(0.060, 0.050), vec2(0.118, 0.040)) - 0.018)
        .min(far(vec2(0.074, 0.112), vec2(0.082, 0.138)) - 0.009)
        + 0.0045 * frayed;
    let mut c = black.lerp(white * 0.86, smooth(0.0045, -0.0045, patch));
    let tip = smooth(0.335, 0.375, s + 0.008 * frayed)
        * smooth(0.024, 0.017, b - m.x + 0.003 * frayed)
        * smooth(0.4990, 0.488, s);
    c = c.lerp(white * 0.80, tip);
    // Scratches.
    let scratch = smooth(
        0.62,
        1.1,
        noise(q * 150.0) + 0.6 * noise(vec2(q.x * 40.0, q.y * 330.0)),
    );
    c = c.lerp(vec3(0.075, 0.075, 0.080), 0.40 * scratch);
    // Below: a dark hem behind, a black face, blots of its own.
    let hem = 0.036 + 0.085 * s + 0.30 * smooth(0.40, 0.50, s) + 0.010 * frayed;
    let dark = smooth(hem + 0.010, hem - 0.012, b - m.x) * smooth(0.030, 0.075, m.z);
    let mut under = white.lerp(vec3(0.058, 0.060, 0.066) * (1.0 + 0.2 * blot), 0.93 * dark);
    let front = smooth(0.012, 0.002, m.x - a + 0.003 * frayed) * smooth(0.20, 0.36, s);
    under = under.lerp(black, 0.8 * front);
    let face = -0.020
        + 0.108 * smooth(0.030, 0.100, m.z + 0.004 * noise(vec2(p.z, p.y) * 60.0))
        + 0.0075 * frayed * smooth(0.010, 0.030, m.x);
    under = under.lerp(
        black * 1.3,
        smooth(face + 0.004, face - 0.004, m.x) * smooth(0.158, 0.145, m.z),
    );
    for (i, [x, z, r]) in [
        [0.302f32, -0.012f32, 0.0085f32],
        [0.318, 0.006, 0.0100],
        [0.326, -0.016, 0.0075],
        [0.340, 0.010, 0.0082],
        [0.296, 0.030, 0.0060],
        [0.312, -0.040, 0.0050],
        [0.350, -0.006, 0.0070],
        [0.258, 0.060, 0.0105],
        [0.262, -0.056, 0.0125],
        [0.266, -0.074, 0.0095],
        [0.255, 0.078, 0.0110],
    ]
    .into_iter()
    .enumerate()
    {
        let d = (q - vec2(x, z)) * vec2(0.8, 1.25);
        let own = noise(q * 85.0 + i as f32 * 7.0);
        under = under.lerp(
            black * 1.6,
            0.94 * smooth(r * 1.12, r * 0.88, d.length() + 0.35 * r * own),
        );
    }
    let (off, there) = slits(m);
    let slot = smooth(0.0030, 0.0008, (off - 0.0008).abs());
    let shade = 0.30 * smooth(0.012, 0.0, off.abs()) * smooth(0.080, 0.110, m.z);
    under = under.lerp(vec3(0.020, 0.014, 0.014), there * slot.max(shade));
    let mid = lift(m.x, s, up) - 0.016 * smooth(0.24, 0.13, m.z);
    // In front the white climbs to the lower lip.
    let mid = mid.max(
        -1.0 + (0.986 + lips(m.z) + 0.004 * noise(vec2(p.z, 3.0) * 70.0))
            * smooth(0.10, 0.09, m.z)
            * smooth(0.040, 0.030, m.x),
    );
    let on = smooth(
        0.0045,
        -0.0045,
        m.y - mid + 0.0022 * frayed * smooth(0.36, 0.20, s),
    );
    let mut c = c.lerp(under, on);
    // The horns are black outside; a pale stroke runs down their inner side.
    if m.x < 0.026 && m.z > 0.070 {
        let mid = 0.0965 - 0.0115 * smooth(-0.036, -0.080, m.x);
        let inner = smooth(0.0, -0.004, m.z - mid) * smooth(-0.010, -0.030, m.x);
        // A pale hem round the open tip.
        let end = -0.0840 - 0.95 * (m.y - HORN[1].y);
        let ring = smooth(0.0030, 0.0008, m.x - end);
        let horn = black.lerp(
            white * 0.7,
            (0.55 * inner * smooth(-0.1, 0.5, frayed)).max(0.75 * ring),
        );
        let hollow = limb(m, HORN[0], HORN[1], 0.0104, 0.0052);
        let horn = horn.lerp(black * 0.5, smooth(0.0, -0.0010, hollow));
        c = c.lerp(horn, smooth(0.022, 0.006, m.x));
    }
    let throat = smooth(0.0010, -0.0002, mouth(m, 0.0014)) * smooth(0.030, 0.020, m.x);
    c.lerp(vec3(0.020, 0.014, 0.015), throat)
}

fn whip(i: usize, n: usize, sway: f32) -> Vec3 {
    let t = i as f32 / n as f32;
    vec3(
        0.490 + 0.40 * t,
        0.006 - 0.020 * sway * t * t,
        0.030 * sway * t * (t * 4.2).sin(),
    )
}

fn thick(t: f32) -> f32 {
    0.0046 * (1.0 - t).powf(0.7) + 0.0008
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manta_wing_lift_is_bilaterally_symmetric_and_curls_with_flap() {
        for s in [0.0_f32, 0.1, 0.2, 0.35, 0.5] {
            let [lead, trail] = edges(s);
            assert!(lead.is_finite() && trail.is_finite());
            assert!(trail > lead, "s={s} trailing edge {trail} must sit behind leading edge {lead}");
        }

        // Bilateral SDF symmetry across disc, horns, head, and tail.
        for up in [-0.28_f32, 0.0, 0.28] {
            for p in [
                vec3(0.05, 0.01, 0.11),
                vec3(0.22, 0.02, 0.30),
                vec3(0.38, -0.01, 0.44),
                vec3(0.18, -0.03, 0.08),
                vec3(-0.04, 0.0, 0.09),
            ] {
                let d_l = far(p, up, 0.004);
                let d_r = far(vec3(p.x, p.y, -p.z), up, 0.004);
                assert!(d_l.is_finite() && d_r.is_finite());
                assert!((d_l - d_r).abs() < 1e-5, "asymmetric SDF at {p:?} up={up}: {d_l} vs {d_r}");

                let c = hide(p, up);
                assert!(c.is_finite() && c.min_element() >= 0.0 && c.max_element() <= 1.5, "bad hide color {c:?}");
            }
        }

        // Wingtip lift scales monotonically with upstroke/downstroke sign.
        let l_down = lift(0.29, 0.5, -0.25);
        let l_zero = lift(0.29, 0.5, 0.0);
        let l_up = lift(0.29, 0.5, 0.25);
        assert!(l_down < l_zero && l_zero < l_up, "expected monotonic tip lift: {l_down} < {l_zero} < {l_up}");
        assert!((l_up - l_zero).abs() > 0.05, "wingtip lift too small: {}", l_up - l_zero);

        // Whip tail extends rearward and flips sides symmetrically with sway.
        let w_pos = whip(8, 10, 0.5);
        let w_neg = whip(8, 10, -0.5);
        assert!(w_pos.is_finite() && w_neg.is_finite() && w_pos.x > 0.49);
        assert!((w_pos.z + w_neg.z).abs() < 1e-5);
    }

    #[test]
    fn manta_mesh_and_flap_cycle_have_valid_normals_and_wingtip_sweep() {
        let body = MANTA.grow();
        assert!(!body.vertices.is_empty() && !body.indices.is_empty());
        assert_eq!(body.indices.len() % 3, 0);

        let n_verts = body.vertices.len() as u32;
        let (mut min_p, mut max_p) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in &body.vertices {
            assert!(v.pos.is_finite() && v.normal.is_finite() && v.colour.is_finite());
            let nlen = v.normal.length();
            assert!((nlen - 1.0).abs() < 1e-2, "non-unit normal length {nlen} at {:?}", v.pos);
            let wsum: f32 = v.weights.iter().sum();
            assert!((wsum - 1.0).abs() < 1e-3, "bone weight sum {wsum}");
            assert!(v.bones.iter().all(|&b| usize::from(b) < body.rest.len()));
            min_p = min_p.min(v.pos);
            max_p = max_p.max(v.pos);
        }
        for tri in body.indices.chunks_exact(3) {
            assert!(tri[0] < n_verts && tri[1] < n_verts && tri[2] < n_verts);
            let a = body.vertices[tri[0] as usize].pos;
            let b = body.vertices[tri[1] as usize].pos;
            let c = body.vertices[tri[2] as usize].pos;
            let area2 = (b - a).cross(c - a).length();
            assert!(area2.is_finite(), "non-finite triangle area");
        }
        // Real 4.6 m wingspan centered symmetrically along X (ahead is -X or Z depending on grow()).
        let span = max_p - min_p;
        assert!(span.max_element() > 3.5 && span.max_element() < 5.5, "unexpected manta span {span:?}");

        let mut ray = MANTA.swimmer(Vec3::ZERO, 0.0, 0.25);
        let wing_n = MANTA.folds.len();
        let left_tip = wing_n;
        let right_tip = 2 * wing_n;
        let (mut min_l, mut max_l) = (f32::MAX, f32::MIN);
        let (mut min_r, mut max_r) = (f32::MAX, f32::MIN);
        for _ in 0..180 {
            ray.step(1.0 / 60.0, vec3(25.0, 0.0, 0.0), false);
            let pose = ray.pose();
            let (trunk_q, trunk_p) = pose.joints[0];
            for (q, p) in &pose.joints {
                assert!(q.is_finite() && p.is_finite());
                assert!((q.length() - 1.0).abs() < 1e-3);
            }
            let l_local = trunk_q.inverse() * (pose.joints[left_tip].1 - trunk_p);
            let r_local = trunk_q.inverse() * (pose.joints[right_tip].1 - trunk_p);
            min_l = min_l.min(l_local.y);
            max_l = max_l.max(l_local.y);
            min_r = min_r.min(r_local.y);
            max_r = max_r.max(r_local.y);
        }
        let sweep_l = max_l - min_l;
        let sweep_r = max_r - min_r;
        assert!(
            sweep_l > 0.15 && sweep_r > 0.15,
            "expected non-zero manta pectoral wingtip sweep: L={sweep_l:.3} R={sweep_r:.3}"
        );
        assert!(
            (sweep_l - sweep_r).abs() < 0.25 * sweep_l.max(sweep_r),
            "expected symmetric wingtip flapping sweep: L={sweep_l:.3} R={sweep_r:.3}"
        );
    }
}
