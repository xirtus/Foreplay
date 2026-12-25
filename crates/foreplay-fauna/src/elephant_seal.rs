//! Northern elephant seals: the bull with his trunk and the cracked shield on
//! his neck, the cow, and her pup of a month, weaned and round. Heads are set
//! by photographs of living ones on the beaches of California (iNaturalist,
//! CC0); the bull's trunk hangs over his mouth, with a deep cleft across it
//! and the nostrils at its end.

use crate::coat::smooth;
use crate::seal::{Coat, HARBOUR, Kind, Paddle, Sight, bell, harbour_roots, mouth, nostrils, onto};
use crate::shape::{both, cut, egg, hash, join, limb, noise};
use bevy_math::{Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// How far it is from the crack between two scales of thick skin, and which
/// scale it is: scales of one unit.
fn scales(p: Vec3) -> (f32, f32) {
    let base = p.floor();
    let (mut a, mut b, mut own) = (9.0f32, 9.0f32, 0.0);
    for k in 0..27 {
        let c = base + vec3((k % 3) as f32, (k / 3 % 3) as f32, (k / 9) as f32) - 1.0;
        let at = c + 0.5 + 0.86 * (vec3(hash(c + 5.1), hash(c + 9.7), hash(c + 2.3)) - 0.5);
        let d = at.distance(p);
        if d < a {
            (a, b, own) = (d, a, hash(c + 1.7));
        } else {
            b = b.min(d);
        }
    }
    (b - a, own)
}

/// Where a bull's shield is, 0 to 1: throat, sides of the neck and chest.
fn shield(s: f32, up: f32, p: Vec3) -> f32 {
    let rag = 0.35 * noise(p * 3.1) + 0.20 * noise(p * 9.0);
    // Its edge slants from the throat, close under the eye, up and back.
    let edge = 0.035 + 0.13 * smooth(-0.6, 0.6, up);
    smooth(edge - 0.015, edge + 0.035, s + 0.05 * rag)
        * smooth(1.25, 0.90, s + 0.35 * rag)
        * smooth(0.70, 0.40, up + 0.6 * rag)
}

fn cracked(p: Vec3) -> (f32, f32) {
    let bent = p + 0.022 * crate::shape::flow(p * 11.0) + 0.006 * crate::shape::flow(p * 60.0);
    let (gap, own) = scales(bent * vec3(52.0, 40.0, 40.0));
    // Some cracks run deep, some are nearly closed, and long ones run on.
    let much = 0.70 + 0.30 * smooth(-0.5, 0.4, noise(p * 17.0) + 0.5 * noise(p * 41.0));
    let long = scales(bent * vec3(21.0, 11.0, 11.0) + 7.0).0;
    ((gap / much).min(1.7 * long), own)
}

fn bull_hide(s: f32, round: f32, p: Vec3) -> f32 {
    let up = round.cos();
    let own = noise(vec3(s * 3.2, round * 1.2, 3.0));
    // Deep folds behind the head, shallow ones on along the body.
    let neck = smooth(0.32, 0.46, s) * smooth(1.35, 0.8, s);
    let fold = (s * 62.0 + 3.2 * own + 0.9 * up).sin().abs().powf(0.6);
    let fold = fold * smooth(-0.35, 0.45, noise(vec3(s * 5.0, round * 1.7, 9.0)));
    let far = smooth(0.8, 1.4, s) * smooth(3.7, 3.0, s);
    let fine = noise(vec3(s * 26.0, round * 2.3, 1.0)) * (0.4 + noise(p * 4.0)).max(0.0);
    let plate = shield(-p.x, up, p);
    let gap = if plate > 0.01 { cracked(p).0 } else { 1.0 };
    // The fold that parts the head from the neck, and one behind it.
    let x = -p.x - 0.012 * noise(p * 11.0) - 0.03 * up;
    let jowl = bell(x - 0.030, 0.007) + 0.7 * bell(x - 0.115, 0.009) + 0.6 * bell(x - 0.215, 0.010);
    let jowl = jowl * smooth(-0.15, -0.55, up);
    0.0085 * neck * fold - 0.0130 * jowl - 0.0100 * noise(p * 2.6) * smooth(0.3, 0.8, s)
        + 0.0030 * far * fine
        - 0.0060 * plate * smooth(0.16, 0.01, gap)
        + 0.0022 * plate * noise(p * 60.0)
}

fn bull_lips(_: Vec3) -> f32 {
    // His trunk lies on his chin, and no line of a mouth shows.
    -900.0
}

/// How far a place is from the middle of his chin, seen from the side.
fn chin(q: Vec3) -> f32 {
    (q.truncate() - vec2(163.0, -234.0)).length()
}

const TIP: Vec3 = vec3(172.0, -256.0, 25.0);

/// A bull's head, in millimetres.
fn bull_face(q: Vec3) -> f32 {
    let m = both(q);
    // Skull under fat, and heavy jowls.
    let mut d = egg(q - vec3(-92.0, -12.0, 0.0), vec3(165.0, 146.0, 158.0));
    d = join(
        d,
        egg(m - vec3(-72.0, -125.0, 66.0), vec3(175.0, 105.0, 108.0)),
        60.0,
    );
    // The upper jaw, broad below and narrow at the top.
    d = join(
        d,
        limb(
            q * vec3(1.0, 1.0, 1.10),
            vec3(0.0, -78.0, 0.0),
            vec3(128.0, -128.0, 0.0),
            100.0,
            74.0,
        ) * 0.92,
        46.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(-20.0, -160.0, 62.0),
            vec3(100.0, -152.0, 42.0),
            66.0,
            46.0,
        ),
        40.0,
    );
    // Brows, and the hollow in front of the eyes.
    d = join(
        d,
        egg(m - vec3(-30.0, 56.0, 66.0), vec3(60.0, 30.0, 36.0)),
        40.0,
    );
    d += 2.0 * (-(m - vec3(44.0, -14.0, 86.0)).length_squared() / 900.0).exp();
    // The trunk: a first swelling from the brow, a cleft, and the end that
    // hangs over the mouth.
    let root = limb(
        q * vec3(1.0, 1.0, 1.14 - 0.28 * smooth(10.0, 130.0, q.x)),
        vec3(24.0, -30.0, 0.0),
        vec3(128.0, -62.0, 0.0),
        114.0,
        84.0,
    );
    d = join(d, root, 26.0 + 46.0 * smooth(25.0, 75.0, m.z));
    let wide = q * vec3(1.0, 1.0, 0.84);
    let end = limb(
        wide,
        vec3(220.0, -121.0, 0.0),
        vec3(230.0, -180.0, 0.0),
        82.0,
        82.0,
    );
    // It curls back under itself, towards the mouth.
    let end = join(
        end,
        limb(
            wide,
            vec3(226.0, -184.0, 0.0),
            vec3(164.0, -218.0, 0.0),
            78.0,
            47.0,
        ),
        20.0,
    );
    // The cleft is only on top: below both are one.
    let k = 7.0 + 44.0 * smooth(-90.0, -150.0, q.y).max(0.9 * smooth(24.0, 78.0, m.z));
    d = join(d, end, k);
    // Wrinkles run across it, and up over the brow.
    let run = q.x * 0.72 - q.y * 0.70;
    let on = smooth(70.0, 130.0, q.x) * smooth(-300.0, -240.0, q.y);
    let own = noise(q * 0.012 + 4.0);
    let ring = (run * 0.20 + 5.0 * own).sin().abs().powf(0.7);
    d += 0.8 * on * (ring - 0.6) * smooth(-0.5, 0.3, noise(q * 0.022));
    d += 1.1 * on * noise(q * vec3(0.10, 0.10, 0.05));
    let brow = smooth(-70.0, -20.0, q.x) * smooth(95.0, 40.0, q.x) * smooth(30.0, 60.0, q.y);
    d += 0.5 * brow * (q.y * 0.20 + 0.05 * q.x + 3.0 * own).sin();
    // Pads of the whiskers, creased between the rows.
    let pad = m - vec3(122.0, -148.0, 60.0);
    // Skin like an elephant's: a net of fine lines everywhere.
    let net = noise(q * vec3(0.050, 0.085, 0.085))
        .abs()
        .min(noise(q * vec3(0.085, 0.050, 0.050) + 7.0).abs());
    d += 0.35 * smooth(0.10, 0.0, net) * smooth(-0.4, 0.3, own);
    d = join(d, egg(pad, vec3(58.0, 36.0, 40.0)), 24.0);
    let creased = smooth(1.2, 0.6, (pad / vec3(62.0, 40.0, 48.0)).length());
    d += 0.8 * creased * ((m.y + 0.45 * m.x) * 0.52).sin();
    // The mouth is a crease round the chin, tucked under the trunk.
    d += 8.0 * bell(chin(q) - 41.0, 4.5) * smooth(-238.0, -216.0, q.y);
    // Deep folds where the jowl meets the neck, only low down.
    let own = 6.0 * noise(q * 0.02);
    let one = q.x + 38.0 + 0.30 * (q.y + 122.0) + own;
    let two = q.x - 15.0 + 0.27 * (q.y + 170.0) - own;
    d += 9.0 * bell(one, 8.0) * smooth(-95.0, -150.0, q.y);
    d += 6.0 * bell(two, 6.0) * smooth(-150.0, -190.0, q.y);
    // The chin itself, round and full.
    d = join(
        d,
        egg(m - vec3(163.0, -238.0, 0.0), vec3(40.0, 34.0, 60.0)),
        5.0,
    );
    // Lower jaw under the trunk.
    d = join(
        d,
        egg(m - vec3(78.0, -206.0, 14.0), vec3(100.0, 38.0, 58.0)),
        22.0,
    );
    // Nostrils look down and ahead from the end of the trunk.
    let way = vec3(-0.30, -0.95, 0.05).normalize();
    let n = m - TIP;
    let flat = n - way * n.dot(way);
    let hole = vec2(flat.dot(Vec3::Z) / 11.0, flat.dot(way.cross(Vec3::Z)) / 7.5).length();
    if n.dot(way).abs() < 60.0 {
        d -= 2.5 * bell(hole - 1.5, 0.5);
        d = cut(d, ((hole - 1.0) * 7.0).max(-d - 34.0), 4.0);
    }
    d
}

fn bull_nose(_: Vec3) -> f32 {
    0.0
}

fn bull_hole(m: Vec3) -> f32 {
    let way = vec3(-0.30, -0.95, 0.05).normalize();
    smooth(
        12.0,
        6.0,
        limb(m, TIP - way * 40.0, TIP - way * 6.0, 0.0, 0.0),
    )
}

fn bull_roots() -> Vec<(Vec3, f32)> {
    let mut all = Vec::new();
    for row in 0..5 {
        for k in 0..6 {
            let (r, t) = (row as f32 / 4.0, (k as f32 + 0.5 * (row % 2) as f32) / 6.0);
            let own = vec3(hash(vec3(r, t, 1.0)), hash(vec3(r, t, 2.0)), 0.0) - 0.5;
            let p = vec3(172.0 - 84.0 * t, -132.0 - 42.0 * r + 10.0 * t, 170.0) + own * 11.0;
            // Those in front are worn to stubs.
            let long = 16.0 + 150.0 * t * t;
            all.push((onto(bull_face, p, Vec3::Z), long));
        }
    }
    for (x, z, long) in [
        (-4.0, 46.0, 46.0),
        (-14.0, 58.0, 62.0),
        (-22.0, 48.0, 40.0),
        (-30.0, 62.0, 54.0),
        (-34.0, 50.0, 30.0),
        (4.0, 58.0, 34.0),
    ] {
        all.push((onto(bull_face, vec3(x, 190.0, z), Vec3::Y), long));
    }
    all
}

/// A bull of ten years, some four metres long.
pub const BULL: Kind = Kind {
    name: "elephant seal bull",
    size: 2.6,
    head: 2.6,
    mm: 0.001,
    sight: Sight {
        who: AnimalEye::Seal,
        at: vec3(-6.0, -3.0, 108.0),
        gaze: vec3(0.52, 0.10, 0.85),
        ball: 27.0,
        open: vec3(9.8, 6.0, 6.0),
        lid: 4.6,
        tilt: 0.0,
    },
    trunk: &[
        [0.16, 0.215, 0.232, 0.062],
        [0.32, 0.268, 0.285, 0.088],
        [0.50, 0.325, 0.350, 0.120],
        [0.80, 0.400, 0.440, 0.160],
        [1.20, 0.470, 0.525, 0.190],
        [1.70, 0.480, 0.540, 0.195],
        [2.20, 0.440, 0.490, 0.185],
        [2.70, 0.350, 0.395, 0.170],
        [3.20, 0.235, 0.280, 0.155],
        [3.55, 0.155, 0.195, 0.145],
        [3.80, 0.095, 0.130, 0.140],
        [3.95, 0.055, 0.080, 0.136],
    ],
    ear: vec3(-126.0, 2.0, 150.0),
    pinna: None,
    face: bull_face,
    lips: bull_lips,
    nose: bull_nose,
    hole: bull_hole,
    roots: bull_roots,
    pads: [156.0, 72.0],
    droop: 0.1,
    bristle: vec3(0.42, 0.37, 0.30),
    hide: bull_hide,
    fur: 0.55,
    reach: [vec3(-330.0, -390.0, -290.0), vec3(330.0, 170.0, 290.0)],
    fore: Paddle {
        long: 0.460,
        wide: [0.105, 0.125],
        thick: [0.050, 0.020],
        toes: [1.0, 0.95, 0.86, 0.75, 0.62],
        web: 0.06,
        claw: 0.034,
        nail: 0.955,
        bony: 1.0,
        sweep: 0.0,
        arm: [0.234, 0.146],
    },
    hind: Paddle {
        long: 0.620,
        wide: [0.090, 0.170],
        thick: [0.046, 0.016],
        toes: [1.0, 0.84, 0.74, 0.83, 0.98],
        web: 0.13,
        claw: 0.010,
        nail: 0.955,
        bony: 1.0,
        sweep: 0.0,
        arm: [0.260, 0.094],
    },
    oars: None,
    mass: 1900.0,
};

fn bull_dye(kind: &Kind, p: Vec3) -> Vec3 {
    let s = -p.x;
    let [high, wide, low] = kind.at(s);
    let up = ((p.y + low) / high).clamp(-1.0, 1.0);
    let cloud = noise(p * 2.1) + 0.5 * noise(p * 6.0);
    let m = both(p) / kind.mm;
    // Slate brown, old fur bleached on the back, dark below.
    let mut c = vec3(0.126, 0.117, 0.110).lerp(
        vec3(0.196, 0.176, 0.158),
        smooth(0.1, 0.9, up + 0.45 * cloud),
    );
    c *= 1.0 + 0.14 * noise(p * 16.0) + 0.10 * noise(p * vec3(60.0, 110.0, 110.0));
    let head = smooth(0.42, 0.20, s);
    c = c.lerp(
        vec3(0.172, 0.160, 0.148) * (1.0 + 0.35 * cloud + 0.22 * noise(p * 21.0)),
        0.75 * head,
    );
    // The shield: pale pink thick skin, dark in its cracks.
    let round = (p.z / wide).atan2((p.y + low) / high);
    let q = vec3(p.x, p.y + low, p.z);
    let plate = shield(s, round.cos(), q);
    if plate > 0.01 {
        let (gap, own) = cracked(q);
        let worn = vec3(0.440, 0.375, 0.315).lerp(vec3(0.225, 0.190, 0.165), own * own);
        let worn = worn * (1.0 + 0.35 * noise(q * 70.0));
        let there = plate * smooth(-1.10, -0.25, noise(q * 5.0) + 0.5 * (own - 0.5));
        c = c.lerp(worn, 0.85 * there);
        c *= 1.0 - 0.80 * plate * smooth(0.15, 0.02, gap);
    }
    // Scars of old fights: thin pale lines, most on trunk and neck.
    let scar = |o: f32, wide: f32| {
        let n = noise(p * vec3(7.0, 10.0, 10.0) + o);
        let much = smooth(0.25, 0.55, noise(p * 9.0 + 2.0 * o));
        smooth(wide, 0.2 * wide, n.abs()) * much
    };
    let where_ = 0.25 + 0.75 * smooth(1.3, 0.3, s);
    c = c.lerp(
        vec3(0.36, 0.28, 0.23),
        0.30 * where_
            * scar(3.0, 0.030).max(scar(11.0, 0.022))
            * smooth(-0.3, 0.4, noise(p * 40.0)),
    );
    if s < 0.35 {
        // The end of the trunk is scuffed pink and grey.
        let on = smooth(150.0, 240.0, m.x)
            * smooth(
                -0.1,
                0.45,
                noise(m * 0.030) + 0.9 * noise(m * 0.13) + 0.4 * noise(m * 0.3),
            );
        c = c.lerp(vec3(0.300, 0.236, 0.216), 0.50 * on);
        // His chin is tan, and rough as bark.
        let tan = smooth(44.0, 34.0, chin(m)) * smooth(-262.0, -200.0, m.y + 40.0);
        c = c.lerp(
            vec3(0.215, 0.175, 0.125) * (1.0 + 0.4 * noise(m * 0.16)),
            0.7 * tan,
        );
        c = c.lerp(
            vec3(0.024, 0.021, 0.020),
            0.78 * smooth(
                1.0,
                0.45,
                kind.sight.out(m - kind.sight.at) - 1.40 + 0.25 * cloud,
            ),
        );
        let lid = kind.bare(p);
        c = c.lerp(vec3(0.013, 0.011, 0.011), lid);
        c *= 1.0 - 0.85 * kind.within(p);
    }
    c
}

/// How a bull is coloured.
pub const SCARRED: Coat = Coat {
    back: vec3(0.150, 0.118, 0.092),
    belly: vec3(0.110, 0.088, 0.072),
    spot: vec3(0.030, 0.024, 0.021),
    many: [0.0, 0.0],
    seed: 1.0,
    own: Some(bull_dye),
};

/// A cow's head: that of any seal, with a deep blunt nose that juts out over
/// her mouth.
fn cow_face(q: Vec3) -> f32 {
    let m = both(q);
    let mut d = egg(q - vec3(-70.0, -25.0, 0.0), vec3(90.0, 67.0, 80.0));
    d = join(
        d,
        egg(m - vec3(-50.0, -58.0, 31.0), vec3(80.0, 50.0, 54.0)),
        34.0,
    );
    d = join(
        d,
        limb(
            q * vec3(1.0, 1.0, 1.45),
            vec3(-4.0, -17.0, 0.0),
            vec3(80.0, -23.0, 0.0),
            54.0,
            37.0,
        ) * 0.80,
        24.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(18.0, -18.0, 20.0),
            vec3(62.0, -33.0, 22.0),
            15.0,
            23.0,
        ),
        16.0,
    );
    d = join(
        d,
        limb(
            m,
            vec3(-26.0, -62.0, 36.0),
            vec3(54.0, -66.0, 20.0),
            40.0,
            25.0,
        ),
        26.0,
    );
    d = join(
        d,
        egg(m - vec3(72.0, -48.0, 27.0), vec3(37.0, 28.0, 30.0)),
        17.0,
    );
    d = join(
        d,
        egg(m - vec3(94.0, -21.0, 6.0), vec3(28.0, 18.0, 19.0)),
        13.0,
    );
    d = join(
        d,
        egg(m - vec3(52.0, -75.0, 8.0), vec3(43.0, 20.0, 29.0)),
        12.0,
    );
    d = join(
        d,
        egg(m - vec3(-10.0, 14.0, 34.0), vec3(27.0, 12.0, 20.0)),
        16.0,
    );
    d = join(d, egg(m - vec3(-14.0, 21.0, 26.0), Vec3::splat(8.0)), 14.0);
    d = mouth(d, q);
    nostrils(d, m, vec3(119.0, -31.0, 6.4), vec3(113.0, -13.0, 12.5), 1.0)
}

fn cow_nose(m: Vec3) -> f32 {
    let d = limb(
        m,
        vec3(119.0, -31.0, 5.0),
        vec3(112.0, -12.0, 12.0),
        6.0,
        6.5,
    );
    smooth(5.0, -0.5, d)
}

fn cow_hole(m: Vec3) -> f32 {
    let d = limb(
        m,
        vec3(114.0, -29.0, 6.4),
        vec3(108.0, -14.0, 11.8),
        2.6,
        3.4,
    );
    smooth(0.8, -0.4, d)
}

fn cow_hide(s: f32, round: f32, p: Vec3) -> f32 {
    let k = 1.0 / COW.size;
    (HARBOUR.hide)(s * k, round, p * k) / k * 0.8
}

/// A grown cow, some three metres long.
pub const COW: Kind = Kind {
    name: "elephant seal cow",
    size: 1.72,
    head: 1.55,
    mm: 0.00155,
    sight: Sight {
        who: AnimalEye::Seal,
        at: vec3(-9.0, -7.0, 40.0),
        gaze: vec3(0.76, 0.20, 0.62),
        ball: 18.0,
        open: vec3(14.2, 11.2, 10.0),
        lid: 1.6,
        tilt: 0.0,
    },
    trunk: &[
        [0.09, 0.112, 0.118, 0.046],
        [0.20, 0.138, 0.144, 0.066],
        [0.34, 0.172, 0.180, 0.084],
        [0.52, 0.220, 0.232, 0.102],
        [0.74, 0.268, 0.288, 0.118],
        [1.00, 0.296, 0.322, 0.126],
        [1.28, 0.298, 0.326, 0.126],
        [1.56, 0.274, 0.300, 0.120],
        [1.84, 0.226, 0.250, 0.110],
        [2.10, 0.164, 0.190, 0.100],
        [2.34, 0.105, 0.135, 0.090],
        [2.52, 0.062, 0.090, 0.084],
        [2.60, 0.036, 0.056, 0.080],
    ],
    ear: vec3(-60.0, 0.0, 77.0),
    pinna: None,
    face: cow_face,
    lips: HARBOUR.lips,
    nose: cow_nose,
    hole: cow_hole,
    roots: || harbour_roots(cow_face),
    pads: [100.0, 54.0],
    droop: 1.0,
    bristle: vec3(0.030, 0.022, 0.018),
    hide: cow_hide,
    fur: 0.8,
    reach: [vec3(-88.0, -112.0, -110.0), vec3(134.0, 74.0, 110.0)],
    fore: Paddle {
        long: 0.320,
        wide: [0.066, 0.080],
        thick: [0.029, 0.013],
        toes: [1.0, 0.96, 0.88, 0.77, 0.64],
        web: 0.07,
        claw: 0.026,
        nail: 0.955,
        bony: 1.0,
        sweep: 0.0,
        arm: [0.155, 0.096],
    },
    hind: Paddle {
        long: 0.430,
        wide: [0.058, 0.112],
        thick: [0.029, 0.011],
        toes: [1.0, 0.86, 0.77, 0.85, 0.98],
        web: 0.13,
        claw: 0.008,
        nail: 0.955,
        bony: 1.0,
        sweep: 0.0,
        arm: [0.172, 0.062],
    },
    oars: None,
    mass: 550.0,
};

/// Countershaded without spots: `above`, `below`, and the mask of the face.
fn plain(kind: &Kind, p: Vec3, above: Vec3, below: Vec3, mask: Vec3) -> Vec3 {
    let s = (-p.x).max(0.0);
    let k = 1.0 / kind.size;
    let [high, _, low] = kind.at(s);
    let up = ((p.y + low) / high).clamp(-1.0, 1.0);
    let cloud = noise(p * 5.0 * k) + 0.5 * noise(p * 15.0 * k);
    let mut c = below.lerp(above, smooth(-0.55, 0.55, up + 0.35 * cloud));
    c *= 1.0 + 0.10 * cloud + 0.10 * noise(p * vec3(60.0, 170.0, 170.0));
    // Small old scars and stains.
    let mark = smooth(0.42, 0.62, noise(p * vec3(24.0, 38.0, 38.0) * k))
        * smooth(0.1, 0.5, noise(p * 7.0 * k));
    c = c.lerp(above * 0.55, 0.5 * mark);
    let m = both(p) / kind.mm;
    if p.length() < 0.30 * kind.head {
        let sight = &kind.sight;
        let e = (m - sight.at - sight.gaze.normalize() * sight.ball).length();
        c = c.lerp(mask, 0.80 * smooth(30.0, 13.0, e + 5.0 * cloud));
        let snout = smooth(56.0, 96.0, m.x + 8.0 * cloud) * smooth(-66.0, -44.0, m.y);
        c = c.lerp(mask * 1.25, 0.70 * snout);
        let bare = kind.bare(p);
        c = c.lerp(vec3(0.022, 0.018, 0.017), bare);
        c *= 1.0 - 0.8 * kind.within(p);
    }
    c
}

/// A cow in her fresh coat.
pub const FAWN: Coat = Coat {
    back: vec3(0.215, 0.170, 0.125),
    belly: vec3(0.430, 0.355, 0.265),
    spot: vec3(0.070, 0.056, 0.046),
    many: [0.0, 0.0],
    seed: 2.0,
    own: Some(|k, p| plain(k, p, FAWN.back, FAWN.belly, FAWN.spot)),
};

/// A pup of six weeks, weaned: as round as it will ever be, with great eyes.
pub const PUP: Kind = Kind {
    name: "elephant seal pup",
    size: 1.0,
    head: 1.04,
    mm: 0.00104,
    sight: Sight {
        ball: 20.5,
        open: vec3(16.2, 13.2, 11.6),
        lid: 1.7,
        ..COW.sight
    },
    trunk: &[
        [0.06, 0.078, 0.083, 0.032],
        [0.12, 0.098, 0.104, 0.044],
        [0.20, 0.126, 0.133, 0.056],
        [0.30, 0.158, 0.170, 0.068],
        [0.42, 0.188, 0.206, 0.078],
        [0.56, 0.206, 0.228, 0.082],
        [0.72, 0.206, 0.229, 0.082],
        [0.86, 0.186, 0.207, 0.078],
        [1.00, 0.152, 0.171, 0.070],
        [1.14, 0.108, 0.125, 0.062],
        [1.26, 0.070, 0.087, 0.055],
        [1.36, 0.040, 0.057, 0.050],
        [1.41, 0.022, 0.034, 0.048],
    ],
    hide: |s, round, p| 0.7 * (HARBOUR.hide)(s, round, p),
    fur: 1.0,
    fore: Paddle {
        long: 0.190,
        wide: [0.043, 0.052],
        thick: [0.0175, 0.0085],
        claw: 0.020,
        ..COW.fore
    },
    hind: Paddle {
        long: 0.255,
        wide: [0.036, 0.068],
        thick: [0.0175, 0.0070],
        claw: 0.007,
        ..COW.hind
    },
    mass: 130.0,
    ..COW
};

/// The first sleek coat of a pup, silver over cream.
pub const SLEEK: Coat = Coat {
    back: vec3(0.125, 0.122, 0.120),
    belly: vec3(0.470, 0.440, 0.390),
    spot: vec3(0.050, 0.046, 0.045),
    many: [0.0, 0.0],
    seed: 5.0,
    own: Some(|k, p| plain(k, p, SLEEK.back, SLEEK.belly, SLEEK.spot)),
};
