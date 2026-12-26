//! Fishes of the deep sea: the humpback anglerfish, measured on a female that
//! had come up to the light off Tenerife.

use super::{
    BARE, Coat, Dress, Eye, Film, Fin, Inside, Lure, Mouth, PERCH, Plan, ROWER, SOFT, Scales, Seat,
    Spot, Teeth, Trap, flecks, soft_noise,
};
use crate::coat::smooth;
use crate::garibaldi::{beside, noise};
use crate::swim::Stroke;
use bevy_math::{Vec2, Vec3, vec2, vec3};
use foreplay_eyes::AnimalEye;

/// Which way the fibres of its skin run, read off a photograph: they fan out
/// from the corner of the mouth, climb to the breast fin and sweep along the
/// belly. A place, a direction in degrees, and how far that holds.
const GRAIN: [[f32; 4]; 14] = [
    [0.35, 0.02, 128.0, 0.07],
    [0.27, -0.06, 98.0, 0.06],
    [0.31, -0.14, 74.0, 0.07],
    [0.41, -0.10, 122.0, 0.07],
    [0.49, -0.04, 112.0, 0.06],
    [0.53, -0.12, 66.0, 0.06],
    [0.59, -0.18, 38.0, 0.08],
    [0.44, -0.28, 46.0, 0.09],
    [0.36, -0.40, 40.0, 0.09],
    [0.46, 0.22, 26.0, 0.12],
    [0.30, 0.18, 52.0, 0.08],
    [0.74, 0.00, 40.0, 0.12],
    [0.92, 0.12, 18.0, 0.12],
    [0.08, -0.36, -34.0, 0.13],
];

fn grain(p: Vec2, loose: f32) -> Vec2 {
    let mut sum = Vec2::ZERO;
    for [x, y, way, wide] in GRAIN {
        let near = (p - vec2(x, y)).length_squared() / (wide * wide);
        // Fibres have no front end, so directions are added at twice the angle.
        sum += Vec2::from_angle(2.0 * way.to_radians()) / (0.05 + near * near);
    }
    let bent = 0.9 * soft_noise(p * 16.0) + 0.7 * soft_noise(p * 45.0 + 7.0);
    Vec2::from_angle(0.5 * sum.to_angle() + loose * bent)
}

/// `of` drawn out along the fibres, `long` to both sides.
fn drawn<const STEPS: i32>(p: Vec2, way: Vec2, long: f32, of: impl Fn(Vec2) -> f32) -> f32 {
    let (mut sum, mut all) = (0.0, 0.0);
    for k in -STEPS..=STEPS {
        let t = k as f32 / STEPS as f32;
        let much = 1.0 - 0.6 * t * t;
        sum += of(p + way * (t * long)) * much;
        all += much;
    }
    sum / all
}

/// The skin itself: its colour, how far it stands out, and how wet it shines.
fn velvet(p: Vec2) -> (Vec3, f32, f32) {
    let way = grain(p, 1.0);
    let ragged = p + 0.0024 * vec2(soft_noise(p * 130.0), soft_noise(p * 130.0 + 40.0));
    // Thin and worn here, dark and thick there, with ragged edges.
    let cloud = 0.75 * soft_noise(ragged * 7.0 + 2.0)
        + 0.45 * soft_noise(ragged * 19.0 + 5.0)
        + 0.28 * soft_noise(ragged * 60.0 + 8.0);
    // Threads as fine as hairs that fork and join.
    let line =
        |k: f32, s: f32, thin: f32| move |q: Vec2| smooth(thin, 0.0, soft_noise(q * k + s).abs());
    let hair = smooth(
        0.22,
        0.65,
        drawn::<3>(ragged, way, 0.0060, line(85.0, 3.0, 0.11)),
    )
    .max(
        0.8 * smooth(
            0.22,
            0.65,
            drawn::<3>(ragged, way, 0.0045, line(150.0, 44.0, 0.14)),
        ),
    );
    let hair = hair * smooth(-0.25, 0.35, cloud + 0.7 * soft_noise(p * 24.0 + 12.0));
    let silk = drawn::<3>(ragged, way, 0.0050, |q| soft_noise(q * 280.0));
    // Dark pits, longer than wide, lie close together in places.
    let pit = smooth(
        0.08,
        0.40,
        drawn::<3>(ragged, way, 0.0045, |q| soft_noise(q * 200.0 + 60.0)),
    ) * smooth(-0.30, 0.20, soft_noise(p * 9.0 + 31.0));
    // Loose skin hangs in folds from the breast fin down to the belly, and
    // along that; the light catches their crests.
    let to = |a: Vec2, b: Vec2| {
        let t = ((p - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
        p.distance(a + (b - a) * t)
    };
    let (arm, low) = (vec2(0.530, 0.0), vec2(0.595, -0.165));
    let slack = smooth(0.085, 0.015, to(arm, low) + 0.030 * soft_noise(p * 21.0)).max(
        0.8 * smooth(
            0.055,
            0.010,
            to(low, vec2(0.76, -0.075)) + 0.020 * soft_noise(p * 21.0),
        ),
    );
    let (mut roll, mut crest) = (0.0, 0.0);
    if slack > 0.0 {
        let taut = grain(p, 0.55);
        let bent = p + 0.0012 * vec2(soft_noise(p * 170.0), soft_noise(p * 170.0 + 40.0));
        roll = drawn::<4>(bent, taut, 0.020, |q| soft_noise(q * 60.0 + 80.0));
        let strands = drawn::<9>(bent, taut, 0.0095, line(170.0, 71.0, 0.14));
        crest = (0.35 * smooth(0.02, 0.34, roll) + 1.10 * smooth(0.22, 0.52, strands)) * slack;
    }
    let shade = smooth(
        0.085,
        0.030,
        p.distance(vec2(0.655, 0.0)) + 0.030 * soft_noise(p * 25.0),
    );
    let turned = Vec2::from_angle(0.6).rotate(p);
    let dust = 0.5 + 0.55 * noise(turned * 640.0) + 0.45 * noise(p * 990.0 + 5.0);
    let dust = dust.clamp(0.0, 1.2);
    let glint = smooth(0.80, 0.97, 0.5 + 0.5 * noise(turned * 560.0 + 9.0));
    let worn = (0.20 + 0.32 * cloud + 0.42 * silk + 0.42 * hair + 0.12 * crest
        - 0.22 * pit
        - 0.20 * shade)
        .max(0.02)
        * (0.55 + 1.05 * dust * dust)
        + 0.90 * crest * (0.6 + 0.5 * dust)
        + 0.70 * glint * (0.22 + hair + crest + 0.5 * cloud).max(0.0);
    let ground = vec3(0.031, 0.017, 0.028).lerp(
        vec3(0.056, 0.025, 0.036),
        smooth(-0.3, 0.3, soft_noise(p * 5.0 + 70.0)),
    );
    let c = ground.lerp(vec3(0.248, 0.207, 0.325), worn.clamp(0.0, 1.7));
    let lift = 0.0050 * slack * roll + 0.0004 * hair + 0.0005 * silk - 0.0006 * pit
        + 0.0011 * soft_noise(p * 24.0)
        + 0.0003 * soft_noise(ragged * 70.0)
        + 0.00012 * soft_noise(p * 480.0);
    (c, lift, (0.4 * hair + 0.7 * crest).min(1.0))
}

fn hide(s: &Spot) -> Coat {
    let p = s.p;
    let (mut c, lift, wet) = velvet(p);
    // Darkest over the back, palest on the chin.
    c *= 1.0 - 0.58 * smooth(0.60, 0.88, s.up);
    let chin = smooth(0.17, 0.02, p.x + 0.20 * (p.y + 0.30).max(0.0));
    // The same fibres and grain, only paler.
    let own = (c.z / 0.13).min(1.4);
    let chalk = 0.5 + 0.5 * soft_noise(p * vec2(9.0, 16.0) + 3.0);
    c = c.lerp(
        vec3(0.440, 0.375, 0.480),
        (chin * (0.16 + 0.52 * own) * (0.55 + 0.75 * chalk)).min(0.92),
    );
    // Redder low on the throat.
    let red = smooth(-0.30, -0.46, p.y) * smooth(0.18, 0.30, p.x);
    c = c.lerp(c * vec3(2.4, 1.9, 1.9), red);
    // The root of the tail is dark, as the skin on its rays is.
    c = c.lerp(
        vec3(0.034, 0.016, 0.026),
        0.85 * smooth(0.90, 0.99, p.x + 0.035 * soft_noise(p * vec2(9.0, 38.0))),
    );
    // Small warts with which it feels the water, white, each its own size.
    let mut on = 0.0f32;
    for (size, many, turn) in [(0.028, 0.82, 0.5), (0.015, 0.93, -1.1)] {
        // Longer than wide, and ragged.
        let q = Vec2::from_angle(turn).rotate(p) / vec2(1.8, 1.0) + 0.0007 * soft_noise(p * 900.0);
        let (d, own) = flecks(q / size + 5.0, 0.95);
        let r = 0.0004 + 0.0007 * (own * 57.0).fract();
        on = on.max(smooth(1.25, 0.75, d * size / r) * smooth(many, many + 0.02, own));
    }
    // One row runs along behind the upper lip.
    let row = (beside(HUMPBACK.mouth.cleft, p).abs() - 0.017).abs();
    let step = ((p.y * 62.0 + 0.5 * soft_noise(p * 40.0)).fract() - 0.5).abs() / 62.0;
    let line = smooth(0.0019, 0.0011, row.hypot(step)) * smooth(0.02, -0.01, p.y);
    c = c.lerp(
        vec3(0.62, 0.58, 0.70),
        0.85 * on.max(line * smooth(0.0, 0.1, p.x - 0.16)),
    );
    // A pale wart before the eye is its nose, with a dark pit over it.
    let from = p - vec2(0.2737, 0.0718);
    let nose = from.length();
    let own = soft_noise(p * 260.0);
    let pit = (from - vec2(0.001, 0.020)).length();
    c *= 1.0 - 0.85 * smooth(0.013, 0.006, pit + 0.004 * own);
    c = c.lerp(
        vec3(0.50, 0.44, 0.60) * (1.0 + 0.5 * own),
        0.85 * smooth(0.0100, 0.0065, nose + 0.0040 * own),
    );
    let mut coat = Coat::dull(c);
    coat.rough = 0.78 - 0.26 * wet;
    let wart = smooth(0.012, 0.004, nose + 0.0030 * own);
    coat.lift = lift + 0.006 * wart - 0.004 * smooth(0.013, 0.006, pit) + 0.0008 * on;
    coat
}

/// What hangs and swells on it: the arm of the breast fin and the small gill
/// opening behind that.
fn swell(p: Vec2, _: f32) -> [f32; 2] {
    let oval = |at: Vec2, turn: f32, size: Vec2| {
        (Vec2::from_angle(turn).rotate(p - at) / size).length_squared()
    };
    // A lobe that carries the fan of the fin, thickest under its rays.
    let arm = (1.0 - oval(vec2(0.652, 0.160), 0.62, vec2(0.128, 0.072))).max(0.0);
    let arm = arm.powf(0.62);
    let gill = smooth(
        1.05,
        0.70,
        oval(vec2(0.732, 0.092), 0.85, vec2(0.046, 0.022)).sqrt(),
    );
    let fold = smooth(
        1.1,
        0.2,
        oval(vec2(0.548, 0.165), -0.85, vec2(0.056, 0.017)).sqrt(),
    );
    // Loose skin over the belly.
    let loose = smooth(-0.10, -0.30, p.y) * smooth(0.35, 0.50, p.x);
    let bag = soft_noise(p * vec2(9.0, 14.0));
    [
        0.016 * arm - 0.034 * gill - 0.011 * fold + 0.009 * loose * bag,
        gill.max(0.9 * fold),
    ]
}

/// Glass between dark rays.
fn pane(u: f32, v: f32, ray: f32, dark: f32) -> Film {
    let own = soft_noise(vec2(u * 70.0, v * 5.0));
    let bone = vec3(0.030, 0.016, 0.030).lerp(
        vec3(0.15, 0.12, 0.21),
        smooth(0.3, 1.0, v) * (0.55 + 0.45 * own),
    );
    // The skin of the body climbs up the rays and hangs in bays between them.
    let root = smooth(0.17, 0.10, v + dark + 0.02 * own - 0.20 * ray);
    let slim = v.powf(1.3);
    let on = smooth(0.03 + 0.50 * slim, 0.12 + 0.72 * slim, ray).max(root);
    let edge = smooth(0.970, 0.995, v);
    // Fine folds of the glassy skin run out between them and catch the light.
    let fold = smooth(0.35, 0.80, soft_noise(vec2(u * 95.0, v * 3.0 + 7.0))) * smooth(0.2, 0.6, v);
    let colour = vec3(0.050, 0.135, 0.245)
        .lerp(vec3(0.34, 0.42, 0.58), (0.6 * edge).max(0.45 * fold))
        .lerp(bone, on);
    // Above 1, light goes straight on through that share of it.
    let glass = 0.66 * (1.0 - on) * (1.0 - 0.5 * edge) * (1.0 - 0.35 * fold);
    Film {
        colour,
        clear: if on > 0.6 { 0.05 } else { 1.0 + glass },
    }
}

pub static HUMPBACK: Plan = Plan {
    name: "anglerfish",
    long: 130.0,
    back: &[
        [0.0000, -0.2310],
        [0.0059, -0.1956],
        [0.0275, -0.1465],
        [0.0729, -0.0903],
        [0.1121, -0.0562],
        [0.1548, -0.0495],
        [0.1600, -0.0400],
        [0.1615, 0.0190],
        [0.1625, 0.0271],
        [0.1665, 0.0582],
        [0.1891, 0.1026],
        [0.2036, 0.1204],
        [0.2479, 0.1600],
        [0.2921, 0.2001],
        [0.3364, 0.2329],
        [0.3806, 0.2591],
        [0.4248, 0.2760],
        [0.4690, 0.2855],
        [0.5133, 0.2864],
        [0.5576, 0.2816],
        [0.6018, 0.2715],
        [0.6461, 0.2606],
        [0.6903, 0.2525],
        [0.7346, 0.2462],
        [0.7788, 0.2389],
        [0.8230, 0.2317],
        [0.8672, 0.2244],
        [0.9115, 0.2190],
        [0.9557, 0.2163],
        [1.0000, 0.2163],
        [1.0299, 0.2172],
    ],
    belly: &[
        [0.0000, -0.2624],
        [0.0063, -0.2941],
        [0.0344, -0.3439],
        [0.0769, -0.3982],
        [0.1403, -0.4525],
        [0.2036, -0.4887],
        [0.2479, -0.4959],
        [0.3081, -0.5007],
        [0.3782, -0.5094],
        [0.4321, -0.5104],
        [0.4480, -0.4932],
        [0.4690, -0.4443],
        [0.5133, -0.3786],
        [0.5576, -0.3258],
        [0.6018, -0.2851],
        [0.6461, -0.2349],
        [0.6903, -0.1836],
        [0.7346, -0.1413],
        [0.7788, -0.1003],
        [0.8230, -0.0633],
        [0.8672, -0.0386],
        [0.9115, -0.0109],
        [0.9557, 0.0262],
        [1.0000, 0.0525],
        [1.0299, 0.0615],
    ],
    wide: &[
        [0.0, 0.0],
        [0.008, 0.05],
        [0.03, 0.085],
        [0.08, 0.125],
        [0.15, 0.165],
        [0.21, 0.203],
        [0.28, 0.232],
        [0.36, 0.246],
        [0.5, 0.243],
        [0.63, 0.2],
        [0.75, 0.137],
        [0.85, 0.084],
        [0.93, 0.05],
        [0.985, 0.027],
        [1.03, 0.004],
    ],
    full: 0.86,
    mouth: Mouth {
        cleft: &[
            [0.1615, 0.0136],
            [0.1690, 0.0127],
            [0.1864, 0.0109],
            [0.2120, 0.0027],
            [0.2311, -0.0195],
            [0.2593, -0.0800],
            [0.2835, -0.1427],
            [0.3023, -0.2081],
            [0.3096, -0.2443],
            [0.3122, -0.2741],
        ],
        gape: 0.35,
        lip: 0.006,
        tip: -0.1615,
        strap: &[],
        strap_wide: 0.0,
        teeth: Teeth::Fangs(17, 0.072),
    },
    cover: &[
        [0.560, 0.120],
        [0.620, 0.090],
        [0.660, 0.040],
        [0.655, -0.030],
        [0.600, -0.080],
    ],
    ridge: &[
        [0.400, 0.050],
        [0.420, 0.000],
        [0.420, -0.050],
        [0.380, -0.100],
    ],
    crisp: 0.0,
    eye: Eye {
        kind: AnimalEye::Angler,
        at: vec2(0.3154, 0.0944),
        open: 0.0180,
        bulge: 0.02,
    },
    nostrils: &[],
    // It has no line along its side, only warts.
    side: &[[1.400, 0.0], [1.500, 0.0]],
    // Nor scales.
    scales: Scales {
        high: 0.010,
        long: 0.80,
        rise: 0.0,
        jitter: 0.0,
        cheek: 0.0,
    },
    keel: [0.0; 3],
    fins: &[
        Fin {
            seat: Seat::Back(0.663, 0.918),
            rim: &[
                [0.6465, 0.3409],
                [0.6675, 0.3971],
                [0.742, 0.4038],
                [0.8467, 0.3761],
                [0.9255, 0.3824],
                [0.9804, 0.3343],
            ],
            rays: 14.0,
            spines: 14.0,
            cut: 0.13,
            wave: vec2(0.020, 9.0),
            dye: |u, v, ray| pane(u, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            seat: Seat::Belly(0.900, 0.966),
            rim: &[[1.0054, -0.0065], [1.0674, 0.0159], [1.0484, 0.0239]],
            rays: 4.0,
            spines: 4.0,
            cut: 0.30,
            dye: |u, v, ray| pane(u, v, ray, 0.0),
            ..SOFT
        },
        Fin {
            rim: &[
                [1.0441, 0.3825],
                [1.104, 0.3313],
                [1.1612, 0.2419],
                [1.2015, 0.1518],
                [1.2357, 0.0691],
                [1.2539, 0.0253],
            ],
            rays: 9.0,
            spines: 9.0,
            cut: 0.10,
            wave: vec2(0.020, 7.0),
            dye: |u, v, ray| pane(u, v, ray, -0.02),
            ..SOFT
        },
        Fin {
            seat: Seat::Breast {
                at: vec2(0.573, 0.169),
                base: 0.118,
                off: 0.32,
                hang: -0.95,
                twist: 0.0,
            },
            rim: &[
                [0.0770, 0.0717],
                [0.1211, 0.0884],
                [0.1593, 0.0789],
                [0.2152, 0.0343],
                [0.2423, -0.0251],
                [0.2320, -0.0883],
                [0.1959, -0.1365],
                [0.1639, -0.1523],
            ],
            rays: 21.0,
            spines: 21.0,
            cut: 0.012,
            dye: |u, v, ray| {
                let skin = vec3(0.42, 0.36, 0.36)
                    * velvet(vec2(0.62 + 0.24 * (u - 0.5) * (0.5 + v), 0.21 * v)).0;
                let far = v + 0.05 * soft_noise(vec2(u * 9.0, 2.0));
                let out = smooth(0.46, 0.66, far);
                let own = soft_noise(vec2(u * 60.0, v * 9.0));
                let rib = vec3(0.125, 0.103, 0.145) * (1.0 + 0.5 * own);
                let streak = 0.5 + 0.5 * soft_noise(vec2(u * 170.0, v * 6.0));
                let pane = vec3(0.027, 0.020, 0.036) * (0.6 + 0.9 * streak) + 0.16 * skin;
                let rim = smooth(0.975, 0.995, v);
                let fan = pane
                    .lerp(rib, (0.75 + 0.35 * own) * smooth(0.62, 0.98, ray))
                    .lerp(vec3(0.19, 0.16, 0.22), 0.5 * rim);
                Film {
                    colour: skin.lerp(fan, out),
                    clear: 0.0,
                }
            },
            ..SOFT
        },
    ],
    dress: Dress {
        folds: Some(swell),
        trap: Some(Trap {
            lower: &[
                [0.0000, -0.2308],
                [0.0059, -0.1952],
                [0.0275, -0.1460],
                [0.0729, -0.0897],
                [0.1121, -0.0556],
                [0.1548, -0.0489],
                [0.1783, -0.0597],
                [0.1992, -0.0799],
                [0.2155, -0.1214],
                [0.2421, -0.1792],
                [0.2688, -0.2339],
                [0.2986, -0.2679],
                [0.3122, -0.2741],
            ],
            maw: vec3(0.030, 0.017, 0.030),
            throat: vec2(0.560, -0.080),
        }),
        lure: Some(Lure {
            way: [
                [0.2181, 0.0884],
                [0.2639, 0.1731],
                [0.3097, 0.2577],
                [0.3543, 0.3307],
                [0.3918, 0.4146],
            ],
            stalk: 0.0058,
            bulb: 0.0215,
        }),
        fleshy: 1.0,
        arm: 0.50,
        ..BARE
    },
    finlets: None,
    paint: hide,
    inside: Inside {
        trunk: 8,
        tail: 11,
        spine: &[
            [0.400, 0.170],
            [0.600, 0.150],
            [0.800, 0.125],
            [1.000, 0.135],
        ],
        flesh: vec3(0.62, 0.52, 0.50),
        red: 0.004,
        fingers: 2,
        throat: 6,
        gas: 0.0,
        ..PERCH
    },
    stroke: Stroke {
        fast: 0.6,
        // 0.24 lengths a second, as a dreamer was filmed.
        slow: 0.04,
        rate: 1.4,
        ..ROWER
    },
};
